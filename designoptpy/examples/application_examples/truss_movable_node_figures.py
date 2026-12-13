# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared model, limit, and figure helpers of the movable-node examples.

The two movable-node examples, ``truss_movable_node_optimization.py`` and
``truss_movable_node_solution_spaces.py``, use one truss model, one rule for the requirement
limits, and one truss figure. This module holds these shared parts, so the two scripts never
import each other.

Terms. A movable node is a truss node whose coordinates a design chooses; the movable
coordinates are the design variables of both examples. A component is a group of design
variables; here, the coordinates of one movable node form one component. A component
solution space is a Cartesian product of one region per movable node: each node may take any
position in its own region, whatever the other nodes take. Each region therefore lies in the
coordinates of the node that it moves, so the figures draw it at that node.

Requirement limits. The limits of every study are the responses of the initial truss, so the
initial truss lies on the boundary of every study: a good design is never more flexible or
heavier than the initial truss. The lower limits 0 are physical, because displacement and mass
are nonnegative. They also set the normalization of the relative deficits: with the limits
``[0, y0]``, the relative deficit of a response ``y`` is ``max(-y / y0, y / y0 - 1)``, which is
``y / y0 - 1`` while ``y >= y0 / 2``. The stress columns have no limits, so they are
diagnostics.

Limits of the figures. The drawn deformation comes from a linear solve and is magnified, so a
large drawn deformation does not mean a large physical one. The region drawings classify a
grid, so they are sampled displays and certify nothing.

- :func:`movable_node_mapping` returns the truss model of a catalogue entry of
  :func:`designoptpy.truss.movable_node_truss_study` as a bottom-up mapping: displacement (mm),
  mass (kg), and the stress of each bar (MPa), with one structural-rejection column.
- :func:`movable_node_layout` returns one component per movable node: the coordinates of one
  node form one group of design variables.
- :func:`movable_node_requirement_limits` sets the limits of a displacement, mass, or combined
  study from the responses of the initial truss.
- :func:`movable_node_displacements` solves the deformation of one drawn design.
- :func:`plot_movable_node_truss` draws a truss figure: the initial, optimized, or sampled
  trusses with their deformations, the support wall, the loads, and the box and component
  regions of a study at the nodes that they move.
- :func:`movable_node_figure`, :func:`draw_movable_node_figure`, and
  :func:`save_movable_node_figure` create, draw, and save such a figure. A spatial figure also
  gets a rotating view: one camera turn as an animated image.

The module has no ``__main__`` block; importing it runs nothing. Importing it imports
Matplotlib.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, TypedDict, Unpack, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.patheffects import Normal, Stroke
from matplotlib.transforms import Bbox, offset_copy
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from numpy.typing import ArrayLike, NDArray

from designoptpy.core import CallableMapping
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.plotting.figures import (
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    set_figure_size,
)
from designoptpy.core.plotting.style import (
    COLUMN_LAYOUTS,
    NEUTRAL_COLOR,
    SHAPE_RATIOS,
    TOL_BRIGHT,
    figure_style,
)
from designoptpy.sso import CandidateRegion, ComponentLayout
from designoptpy.sso.box_plotting import plot_component_boxes
from designoptpy.sso.plotting import plot_component_regions
from designoptpy.truss import (
    MovableNodeTrussStudy,
    TrussDesignRejectedError,
    TrussModel,
    analyze_truss,
    evaluate_movable_node_truss,
    movable_node_positions,
)
from designoptpy.truss.plotting import (
    DEFAULT_MARKER_SIZE,
    TrussDeformationOptions,
    TrussLayers,
    TrussStructureArtists,
    plot_truss_structure,
)

type FloatArray = NDArray[np.float64]
type MovableNodeStudyKind = Literal["displacement", "mass", "displacement-and-mass"]

#: Requirement studies of the movable-node examples, in run order.
STUDY_KINDS: Final[tuple[MovableNodeStudyKind, ...]] = (
    "displacement",
    "mass",
    "displacement-and-mass",
)
#: Label of each study kind, used as a part of figure file names and printed lines.
STUDY_LABELS: Final[dict[MovableNodeStudyKind, str]] = {
    "displacement": "Displacement",
    "mass": "Mass",
    "displacement-and-mass": "DisplacementAndMass",
}
#: Azimuth of the first frame of a rotating view, in degrees.
ROTATION_INITIAL_AZIMUTH: Final[float] = 10.0
#: Length of one camera turn of a rotating view, in seconds.
ROTATION_DURATION: Final[float] = 5.0
#: Frame rate of a rotating view; with the duration, 150 frames.
ROTATION_FRAMES_PER_SECOND: Final[float] = 30.0

# Region layers: the box is the reference against which the component regions are compared, so
# it takes the neutral color. Green and red stay reserved for good and bad designs, and blue is
# the optimized truss.
_PLANAR_COLOR: Final[str] = TOL_BRIGHT["purple"]
_CORNER_COLOR: Final[str] = TOL_BRIGHT["cyan"]
_SAMPLE_COLOR: Final[str] = TOL_BRIGHT["yellow"]
_MOVEMENT_WIDTH: Final[float] = 0.75
"""Width in points of a node-movement line: a quarter of the member width, so it never reads as
a member."""
_MOVEMENT_CASING: Final[float] = 0.72
"""Width, in points, of the white casing on each side of a 2-D node-movement line, so the line
stays apart from a bar that it runs beside or crosses."""
_MARKER_RADIUS: Final[float] = 0.5 * DEFAULT_MARKER_SIZE + 0.5
"""Radius, in points, of a truss node marker with its edge: a 2-D movement line stops there."""
_COINCIDENT_FRACTION: Final[float] = 1e-3
"""Distance, as a fraction of the largest coordinate span, below which optimized nodes count as
one point: their markers cover each other, so a label states their number."""
_LEADER_DOTS: Final[tuple[float, tuple[float, float]]] = (0.0, (1.0, 2.0))
"""Line style of the leader from a node-overlap label to its marker: dots of one line width with
gaps of two, so the leader does not read as a solid movement line of the same width."""
_BOX_LABEL: Final[str] = "box solution space"
_PLANAR_LABEL: Final[str] = "planar-trimming component solution spaces"
_CORNER_LABEL: Final[str] = "corner-removal component solution spaces"
# Many overlaid sampled trusses are thinner and translucent, so the spread of the samples, the
# initial truss, and the boxes stay visible through them. One sampled truss keeps the defaults.
_SAMPLE_CLOUD_OPTIONS: Final[TrussDeformationOptions] = {
    "maximum_linewidth": 1.5,
    "truss_options": {"alpha": 0.65},
}
# A spatial wall covers the supports with a small margin, so it does not dominate the scene.
_WALL_MARGIN_3D: Final[float] = 0.2
# The saved crop keeps the full square of the hidden 3-D axes, and the default projection fills
# only about half of it. The zoom brings the wall and the load node near the frame. The rotating
# view is drawn without it (see save_movable_node_figure).
_ZOOM_3D: Final[float] = 1.2
# Planar figures are drawn in the ISO 216 landscape shape (sqrt(2):1), at the full print width
# (6.4 inches) times the figure size multiplier of the catalogue entry, so two legend columns
# fit above the truss and the truss gets the full width. A spatial scene is about as tall as it
# is wide, so spatial figures are square, with the height of the planar shape: the scene keeps
# its scale without blank side bands.
# The saved file is cut to the drawn content; a spatial one is padded back to the square. A long,
# flat planar truss, whose drawing is wider than 3:1, gets a 4:1 drawing band under its legend
# instead: a drawing to scale cannot reflow, and in the ISO shape a 10:1 truss would fill only a
# strip of the picture.
# Raster files have the default resolution of save_figure.
_FIGURE_WIDTH_CM: Final[float] = COLUMN_LAYOUTS["full"].width * 2.54
_FIGURE_SHAPE: Final[float] = SHAPE_RATIOS["iso_landscape"]
_FIGURE_SHAPE_3D: Final[float] = SHAPE_RATIOS["square"]
_FIGURE_SHAPE_LONG: Final[float] = 4.0
_LONG_CONTENT_RATIO: Final[float] = 3.0


class MovableNodeLayers(TypedDict, total=False):
    """Name the optional layers of one truss figure: the keywords of the truss plot function.

    The keys are the layer keywords of :func:`plot_movable_node_truss`, with the same meaning
    and domain. A typed dictionary declares the value type of each key, so ``**layers`` passes
    type-checked keywords.
    """

    initial_design: ArrayLike | None
    initial_displacements: ArrayLike | None
    optimized_design: ArrayLike | None
    optimized_displacements: ArrayLike | None
    sample_designs: ArrayLike | None
    sample_displacements: ArrayLike | None
    box: Box | None
    planar_regions: Sequence[CandidateRegion] | None
    corner_regions: Sequence[CandidateRegion] | None
    show_legend: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class MovableNodeTrussArtists:
    """Store the artists of one movable-node truss figure, grouped by meaning.

    :func:`plot_movable_node_truss` returns this record. A layer that was not drawn is an empty
    tuple.

    Attributes
    ----------
    structure : TrussStructureArtists
        Trusses, wall, and loads of :func:`designoptpy.truss.plotting.plot_truss_structure`.
        Its ``legend`` is None when the figure legend replaced the structure legend, so no
        record points to a removed artist.
    boxes : tuple of tuple of Artist
        One artist tuple per movable node: the box of that node's coordinates.
    planar, corner : tuple of object
        The artists of :func:`designoptpy.sso.plotting.plot_region` for each region, in node
        order: a filled contour set or an empty tuple in two dimensions, one triangle collection
        in three.
    legend : matplotlib.legend.Legend or None
        Figure legend above the axes, or None with ``show_legend=False``.
    """

    structure: TrussStructureArtists
    boxes: tuple[tuple[Artist, ...], ...]
    planar: tuple[object, ...]
    corner: tuple[object, ...]
    legend: Legend | None


def movable_node_mapping(study: MovableNodeTrussStudy) -> CallableMapping:
    """Return the truss model of a movable-node study as a bottom-up mapping.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.

    Returns
    -------
    CallableMapping
        Mapping of design rows of shape ``(n_samples, n_movable_coordinates)``, in the node-major
        order of the catalogue, to the performance columns ``displacement_in_load_direction``
        (``study.units.length``), ``mass`` (``study.units.mass``), and ``stress[i]``
        (``study.units.stress``) of every bar ``i``, and one physical feasibility column:
        ``-inf`` for an accepted geometry and ``+inf`` for a rejected one (a zero-length bar, a
        collapsed node, or a mechanism). A rejected row has ``+inf`` in every performance
        column.

    Notes
    -----
    The mapping calls :func:`designoptpy.truss.evaluate_movable_node_truss` with the bar area,
    the Young's modulus, and the density of the entry. No second moment of area is given, so the
    model has no buckling column. The :class:`~designoptpy.core.CallableMapping` wrapper is
    required, because the point workflows call ``mapping.response(designs)``. A partial of a
    module-level function keeps a record that holds the mapping picklable.
    """
    return CallableMapping(
        functools.partial(
            evaluate_movable_node_truss,
            definition=study.definition,
            cross_section_areas=study.cross_section_area,
            young_moduli=study.young_modulus,
            density=study.density,
        )
    )


def movable_node_layout(study: MovableNodeTrussStudy) -> ComponentLayout:
    """Return one component per movable node of a movable-node study.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.

    Returns
    -------
    ComponentLayout
        Component ``j`` holds the ``d`` design columns ``d * j`` to ``d * j + d - 1`` of the
        ``j``-th movable node row, in row order, where ``d`` is 2 (planar) or 3 (spatial).

    Raises
    ------
    ValueError
        If a movable node row of ``study.definition.node_positions`` has fixed and movable
        coordinates: ``"the movable-node studies need complete movable coordinate rows"``.

    Notes
    -----
    Every movable node of the seven catalogue entries has a complete row of NaN coordinates,
    so the design columns of one node are contiguous.
    """
    positions = study.definition.node_positions
    movable = np.isnan(positions)
    rows = np.flatnonzero(np.any(movable, axis=1))
    if not np.all(movable[rows]):
        raise ValueError("the movable-node studies need complete movable coordinate rows")
    dimension = positions.shape[1]
    return ComponentLayout(
        tuple(dimension * node + np.arange(dimension) for node in range(len(rows))),
        dimension=dimension * len(rows),
    )


def movable_node_requirement_limits(
    initial_performance: ArrayLike, kind: MovableNodeStudyKind
) -> tuple[FloatArray, FloatArray]:
    """Return the performance limits of one requirement study of a movable-node truss.

    The module docstring explains the rule ("Requirement limits").

    Parameters
    ----------
    initial_performance : array_like of shape (n_performance,)
        Response row of the initial truss: ``[d0, m0, stress...]`` with a finite positive
        displacement ``d0`` and mass ``m0``, at least two entries.
    kind : {"displacement", "mass", "displacement-and-mass"}
        Requirement study.

    Returns
    -------
    lower : FloatArray
        ``[0, 0, -inf, ...]``: one entry per response.
    upper : FloatArray
        ``+inf`` everywhere except ``upper[0] = d0`` (``"displacement"``,
        ``"displacement-and-mass"``) and ``upper[1] = m0`` (``"mass"``,
        ``"displacement-and-mass"``).

    Raises
    ------
    ValueError
        If the row is not one-dimensional with at least two entries, if ``d0`` or ``m0`` is not
        finite and positive, or if ``kind`` is unknown.
    """
    row = np.asarray(initial_performance, dtype=np.float64)
    if row.ndim != 1 or row.size < 2:
        raise ValueError("initial_performance must be a row of at least two responses")
    if not all(math.isfinite(value) and value > 0.0 for value in row[:2]):
        raise ValueError("the initial displacement and mass must be finite and positive")
    kind = parse_choice(kind, STUDY_KINDS, name="kind")
    lower = np.full(row.size, -np.inf)
    lower[:2] = 0.0
    upper = np.full(row.size, np.inf)
    if kind in ("displacement", "displacement-and-mass"):
        upper[0] = row[0]
    if kind in ("mass", "displacement-and-mass"):
        upper[1] = row[1]
    return lower, upper


def movable_node_view_angles(study: MovableNodeTrussStudy) -> tuple[float, float] | None:
    """Return the static three-dimensional view of a spatial study from its camera position.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.

    Returns
    -------
    tuple of float or None
        ``(azimuth, elevation)`` in degrees, or ``None`` when the entry has no camera position
        (every planar entry and ``18-coordinate-spatial``) or the camera sits at the target.

    Notes
    -----
    The target ``c`` is the center of the bounding box of the node positions at the initial
    design: per coordinate, ``(min + max) / 2``. With ``v = camera_position - c``, the azimuth
    is ``degrees(atan2(v_y, v_x))`` and the elevation is
    ``degrees(atan2(v_z, hypot(v_x, v_y)))``. The angles give the viewpoint exactly only with
    equal axis scaling, which the truss figure sets. Matplotlib 3-D views are orthographic, so
    only the direction from the target to the camera matters, not its distance.
    """
    if study.camera_position is None:
        return None
    positions = movable_node_positions(study.initial_design[None, :], study.definition)[0]
    center = (positions.min(axis=0) + positions.max(axis=0)) / 2.0
    direction = study.camera_position - center
    if not np.any(direction):
        return None
    azimuth = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    elevation = math.degrees(
        math.atan2(float(direction[2]), math.hypot(float(direction[0]), float(direction[1])))
    )
    return azimuth, elevation


def movable_node_displacements(
    study: MovableNodeTrussStudy, design: ArrayLike, what: str
) -> FloatArray | None:
    """Return the node displacements of one design, or ``None`` when it has no equilibrium.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.
    design : array_like of shape (n_movable_coordinates,)
        Finite movable coordinates in the node-major order of the catalogue.
    what : str
        Name of the design for the printed line, for example ``"The mass design"`` or
        ``"Sampled truss 2"``.

    Returns
    -------
    FloatArray or None
        Displacements of shape ``(n_nodes, n_dimensions)`` in ``study.units.length``, or
        ``None`` when the analysis rejects the geometry. The function then prints
        ``"{what} has no equilibrium; it is drawn without deformation."``.

    Notes
    -----
    The function fills the movable coordinates with
    :func:`designoptpy.truss.movable_node_positions` and solves the linear equilibrium with
    :func:`designoptpy.truss.analyze_truss`. The evaluator rejects such a row instead of
    failing, so one rejected design, for example a rejected optimum of a stochastic solver,
    must not abort the figures.
    """
    positions = movable_node_positions(
        np.asarray(design, dtype=np.float64)[None, :], study.definition
    )
    definition = study.definition
    try:
        result = analyze_truss(
            TrussModel(
                positions[0],
                definition.connectivity,
                np.full(len(definition.connectivity), study.cross_section_area),
                np.full(len(definition.connectivity), study.young_modulus),
                definition.node_forces,
                definition.prescribed_displacements,
            )
        )
    except TrussDesignRejectedError:
        print(f"{what} has no equilibrium; it is drawn without deformation.", flush=True)
        return None
    return np.asarray(result.displacements, dtype=np.float64)


def plot_movable_node_truss(
    axes: Axes,
    study: MovableNodeTrussStudy,
    *,
    initial_design: ArrayLike | None = None,
    initial_displacements: ArrayLike | None = None,
    optimized_design: ArrayLike | None = None,
    optimized_displacements: ArrayLike | None = None,
    sample_designs: ArrayLike | None = None,
    sample_displacements: ArrayLike | None = None,
    box: Box | None = None,
    planar_regions: Sequence[CandidateRegion] | None = None,
    corner_regions: Sequence[CandidateRegion] | None = None,
    show_legend: bool = True,
) -> MovableNodeTrussArtists:
    """Draw a movable-node truss with its deformations and the regions of a study.

    Layers, in drawing order:

    1. The trusses, the support wall, and the loads of
       :func:`designoptpy.truss.plotting.plot_truss_structure`: the sampled trusses in yellow,
       the initial truss light grey, and the optimized truss blue, each with its deformed copy
       when its displacements are given (displacement scale 25, line width at most 3 points, 2
       points for the initial truss). More than one sampled truss is drawn at most 1.5 points
       wide with opacity 0.5, so the samples do not hide each other, the initial truss, or the
       boxes. A spatial wall covers the supports with a margin of 0.2 of their range. With an
       initial and an optimized truss and no displacements, a thin blue line joins each moved
       node of the initial truss to its optimized position, above the initial truss and below
       the optimized truss, so a reader can trace where each node moved.
    2. The box solution space (``box``): one box per movable node in that node's coordinates,
       neutral grey outlines of 2 points.
    3. The planar-trimming component regions (purple) and the corner-removal component regions
       (cyan), one region per movable node in that node's coordinates. In two dimensions they
       are filled with opacity 0.25 on a grid of step 0.01 of each interval. In three
       dimensions they are surfaces with opacity 0.2 on a grid of step 0.05, without edge
       lines: a region surface is a mesh of many small triangles (a marching-tetrahedra
       surface), and an edge on each triangle would make it look opaque and hide the truss.
    4. The legend (``show_legend``): the truss entries, then one entry per drawn region layer,
       ``"box solution space"``, ``"planar-trimming component solution spaces"``, and
       ``"corner-removal component solution spaces"``.

    The axes stay hidden. The legend is a figure legend in rows above the axes (rows of two in a
    planar figure, three in a spatial one), so it covers no bar and no region. Its placement
    (``"outside upper center"``) needs a figure with constrained layout, as
    :func:`movable_node_figure` creates.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Two-dimensional axes for a planar study, ``Axes3D`` for a spatial study.
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.
    initial_design, optimized_design : array_like, optional
        One design of ``n_movable_coordinates`` finite values in the node-major order of the
        catalogue.
    initial_displacements, optimized_displacements : array_like, optional
        Finite ``(n_nodes, n_dimensions)`` displacements of the drawn initial or optimized
        truss, for example from :func:`movable_node_displacements`.
    sample_designs : array_like of shape (n_samples, n_movable_coordinates), optional
        Finite designs of sampled trusses. An array with no row draws none.
    sample_displacements : array_like of shape (n_samples, n_nodes, n_dimensions), optional
        Finite displacements of the sampled trusses.
    box : Box, optional
        Box solution space of the study, with one dimension per movable coordinate.
    planar_regions, corner_regions : sequence of CandidateRegion, optional
        One component region per movable node, each with one coordinate per node coordinate, in
        node order.
    show_legend : bool, default=True
        Draw the legend.

    Returns
    -------
    MovableNodeTrussArtists
        The artists of each drawn layer.

    Raises
    ------
    ValueError
        If a movable node row has fixed and movable coordinates (``"the movable-node figures
        need complete movable coordinate rows"``), a region sequence does not hold one region
        of the node dimension per movable node, or ``box`` does not have one dimension per
        movable coordinate. These checks run before anything is drawn. The truss function
        raises its own errors before it draws, for example for a design of the wrong length.

    Notes
    -----
    The support wall is an illustration at ``x = 0``. The legend reuses the truss entries of
    the structure figure, because their texts hold the deformation scale of that figure.
    """
    # Step 1: check every layer before anything is drawn.
    positions = study.definition.node_positions
    movable = np.isnan(positions)
    rows = np.flatnonzero(np.any(movable, axis=1))
    if not np.all(movable[rows]):
        raise ValueError("the movable-node figures need complete movable coordinate rows")
    dimension = positions.shape[1]
    node_count = len(rows)
    for name, regions in (("planar_regions", planar_regions), ("corner_regions", corner_regions)):
        if regions is not None and (
            len(regions) != node_count
            or any(region.bounds.dimension != dimension for region in regions)
        ):
            raise ValueError(
                f"{name} must hold one region of {dimension} coordinates per movable node "
                f"({node_count})"
            )
    if box is not None and box.dimension != dimension * node_count:
        raise ValueError(
            f"box must have one dimension per movable coordinate ({dimension * node_count})"
        )
    samples = None if sample_designs is None else np.asarray(sample_designs, dtype=np.float64)
    if samples is not None and samples.ndim == 2 and len(samples) == 0:
        # An array without rows draws no sampled truss.
        samples = None
    three_d = isinstance(axes, Axes3D)
    cloud = samples is not None and len(samples) > 1

    # Step 2: the trusses, the wall, and the loads.
    structure = plot_truss_structure(
        axes,
        study.definition,
        initial_design=initial_design,
        initial_displacements=initial_displacements,
        optimized_design=optimized_design,
        optimized_displacements=optimized_displacements,
        sample_designs=samples,
        sample_displacements=None if samples is None else sample_displacements,
        sample_colors=None if samples is None else [_SAMPLE_COLOR] * len(samples),
        cross_section_areas=study.cross_section_area,
        sample_options=_SAMPLE_CLOUD_OPTIONS if cloud else None,
        show_wall=True,
        wall_margin_fraction=_WALL_MARGIN_3D if three_d else None,
        show_loads=True,
        show_legend=show_legend,
    )

    # The node movements: the comparison of the two shapes shows where each node moved; the
    # deformation figures compare displacements and keep their nodes free of extra lines.
    movement: Artist | None = None
    if (
        initial_design is not None
        and optimized_design is not None
        and initial_displacements is None
        and optimized_displacements is None
        and structure.optimized is not None
    ):
        movement = _draw_node_movement(
            axes, study, initial_design, optimized_design, structure.optimized
        )

    # Step 3: the regions, one per movable node in that node's coordinates. The 3-D box
    # plotter scales the axes to the boxes alone, so the truss limits are kept here and joined
    # with the region limits afterwards.
    truss_limits = (
        [axes.get_xlim(), axes.get_ylim(), cast(Axes3D, axes).get_zlim()] if three_d else []
    )
    layout = movable_node_layout(study)
    boxes: tuple[tuple[Artist, ...], ...] = ()
    if box is not None:
        boxes = plot_component_boxes(axes, box, layout, color=NEUTRAL_COLOR, line_width=2.0)
        if not three_d:
            # A box edge on the axes limit would show only half of its stroke.
            for artist in (item for group in boxes for item in group):
                artist.set_clip_on(False)
    # The 3-D surfaces have no edge lines. An edge on every small triangle of the surface
    # would make it look opaque and hide the truss and the box behind it.
    region_alpha = 0.2 if three_d else 0.25
    layers: list[tuple[tuple[object, ...], str, str]] = []
    for regions, color, label in (
        (planar_regions, _PLANAR_COLOR, _PLANAR_LABEL),
        (corner_regions, _CORNER_COLOR, _CORNER_LABEL),
    ):
        artists: tuple[object, ...] = ()
        if regions is not None and three_d:
            artists = plot_component_regions(
                axes,
                regions,
                step_size=0.05,
                facecolor=color,
                edgecolor="none",
                alpha=region_alpha,
            )
        elif regions is not None:
            artists = plot_component_regions(
                axes, regions, step_size=0.01, colors=[color], alpha=region_alpha
            )
        layers.append((artists, color, label))
    if three_d and (box is not None or planar_regions is not None or corner_regions is not None):
        axes_3d = cast(Axes3D, axes)
        region_limits = [axes_3d.get_xlim(), axes_3d.get_ylim(), axes_3d.get_zlim()]
        joined = [
            (min(truss[0], region[0]), max(truss[1], region[1]))
            for truss, region in zip(truss_limits, region_limits, strict=True)
        ]
        axes_3d.set_xlim(joined[0])
        axes_3d.set_ylim(joined[1])
        axes_3d.set_zlim(joined[2])
    if three_d:
        # Equal scales on the three axes, as set_aspect("equal") sets them, enlarged by the zoom.
        axes_3d = cast(Axes3D, axes)
        spans = np.ptp([axes_3d.get_xlim(), axes_3d.get_ylim(), axes_3d.get_zlim()], axis=1)
        axes_3d.set_box_aspect(tuple(spans), zoom=_ZOOM_3D)

    # Step 4: one legend with the truss entries and one proxy per drawn region layer.
    legend = structure.legend
    proxies: list[Artist] = []
    if box is not None:
        # An outlined rectangle, the shape that the reader looks for around each movable node.
        proxies.append(
            Patch(facecolor="none", edgecolor=NEUTRAL_COLOR, linewidth=2.0, label=_BOX_LABEL)
        )
    for artists, color, label in layers:
        if any(_has_geometry(item) for item in artists):
            proxies.append(Patch(color=color, alpha=region_alpha, label=label))
    if legend is not None:
        # The structure legend has one handle per text, in the same order. It moves to the
        # figure: a figure legend above the axes takes its own layout row, so its width never
        # makes the truss narrower.
        entries = [
            (handle, text.get_text())
            for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True)
            if handle is not None
        ]
        if movement is not None:
            entries.append((movement, "node movement"))
        handles = [handle for handle, _ in entries] + proxies
        texts = [text for _, text in entries] + [str(proxy.get_label()) for proxy in proxies]
        legend.remove()
        structure = replace(structure, legend=None)
        # Rows of two in 2-D, so each truss has one row (undeformed, deformed), as DesignOptRs
        # draws it. Matplotlib fills a legend column by column, so the row order is transposed.
        columns = 3 if three_d else 2
        order = [
            index for column in range(columns) for index in range(column, len(handles), columns)
        ]
        legend = cast(Figure, axes.get_figure(root=True)).legend(
            [handles[index] for index in order],
            [texts[index] for index in order],
            loc="outside upper center",
            ncols=columns,
        )
    return MovableNodeTrussArtists(
        structure=structure,
        boxes=boxes,
        planar=layers[0][0],
        corner=layers[1][0],
        legend=legend,
    )


def _draw_node_movement(
    axes: Axes,
    study: MovableNodeTrussStudy,
    initial_design: ArrayLike,
    optimized_design: ArrayLike,
    optimized: TrussLayers,
) -> Artist | None:
    """Join each moved node of the initial truss to its optimized position by a thin line.

    The lines are dark gray, a color that no truss uses, so a line never reads as a slender bar.
    In 2-D, a white casing keeps each line apart from the bars, and each line stops at the node
    markers at its ends, so the casing cuts no marker: the whole markers give the line its
    direction. A label above the drawing, such as "3 node markers overlap", states how many
    optimized node markers cover each other, and a dotted leader joins it to that marker.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes of the truss figure, two- or three-dimensional.
    study : MovableNodeTrussStudy
        Study whose base geometry the designs complete.
    initial_design, optimized_design : array_like
        Designs of ``n_movable_coordinates`` values, node-major.
    optimized : TrussLayers
        Drawn layers of the optimized truss. They move up by 0.02 in drawing order, so the lines
        lie above the initial truss and below the optimized truss.

    Returns
    -------
    Artist or None
        The legend key of the lines, or None when no node moves by more than 1e-9 of the largest
        coordinate span.
    """
    positions = np.asarray(study.definition.node_positions, dtype=np.float64)
    movable = np.isnan(positions)
    initial = positions.copy()
    initial[movable] = np.asarray(initial_design, dtype=np.float64)
    final = positions.copy()
    final[movable] = np.asarray(optimized_design, dtype=np.float64)
    tolerance = 1e-9 * float(np.max(np.ptp(final, axis=0)))
    moved = np.linalg.norm(final - initial, axis=1) > tolerance
    if not np.any(moved):
        return None
    for layer in optimized:
        if layer is not None:
            layer.set_zorder(layer.get_zorder() + 0.02)
    zorder = optimized[0].get_zorder() - 0.01
    if isinstance(axes, Axes3D):
        lines: Artist = Line3DCollection(
            list(np.stack([initial[moved], final[moved]], axis=1)),
            colors=NEUTRAL_COLOR,
            linewidths=_MOVEMENT_WIDTH,
            zorder=zorder,
        )
        axes.add_collection3d(lines)
        return lines
    # One patch per line: a patch can stop at a given distance, in points, from both ends.
    gap = _MARKER_RADIUS + _MOVEMENT_CASING
    for start, end in zip(initial[moved], final[moved], strict=True):
        axes.add_patch(
            FancyArrowPatch(
                (float(start[0]), float(start[1])),
                (float(end[0]), float(end[1])),
                arrowstyle="-",
                shrinkA=gap,
                shrinkB=gap,
                color=NEUTRAL_COLOR,
                linewidth=_MOVEMENT_WIDTH,
                zorder=zorder,
                path_effects=[
                    Stroke(linewidth=_MOVEMENT_WIDTH + 2.0 * _MOVEMENT_CASING, foreground="white"),
                    Normal(),
                ],
            )
        )
    # Optimized movable nodes at one point draw one marker. The label stands above the drawing,
    # clear of every bar and movement line, and a leader joins it to the marker it names.
    tolerance = _COINCIDENT_FRACTION * float(np.max(np.ptp(final, axis=0)))
    groups: list[tuple[NDArray[np.float64], int]] = []
    for point in final[np.any(movable, axis=1)]:
        group = next(
            (
                index
                for index, (first, _) in enumerate(groups)
                if np.linalg.norm(point - first) < tolerance
            ),
            None,
        )
        if group is None:
            groups.append((point, 1))
        else:
            groups[group] = (groups[group][0], groups[group][1] + 1)
    size = float(plt.rcParams["legend.fontsize"])
    top = float(max(np.max(initial[:, 1]), np.max(final[:, 1])))
    # The text bottom stands 3 points above the highest node plus half of the widest bar.
    above = offset_copy(
        axes.transData,
        fig=cast(Figure, axes.get_figure(root=True)),
        y=0.5 * float(np.max(np.atleast_1d(optimized[0].get_linewidth()))) + 3.0,
        units="points",
    )
    for point, count in groups:
        if count > 1:
            axes.annotate(
                f"{count} node markers overlap",
                (float(point[0]), float(point[1])),
                xytext=(float(point[0]), top),
                textcoords=above,
                ha="center",
                va="bottom",
                fontsize=size,
                color=NEUTRAL_COLOR,
                arrowprops={
                    "arrowstyle": "-",
                    "color": NEUTRAL_COLOR,
                    "linewidth": _MOVEMENT_WIDTH,
                    "linestyle": _LEADER_DOTS,
                    "shrinkA": 0.0,
                    "shrinkB": _MARKER_RADIUS + 0.7,
                },
                zorder=optimized[0].get_zorder() + 0.1,
            )
    return Line2D([], [], color=NEUTRAL_COLOR, linewidth=_MOVEMENT_WIDTH)


def movable_node_figure_size(study: MovableNodeTrussStudy) -> tuple[float, float]:
    """Return the saved size of a movable-node truss figure, in centimetres.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.

    Returns
    -------
    tuple of float
        ``(m * 17, m * 17 / sqrt(2))`` with the figure size multiplier ``m`` of the entry for a
        planar study; the width holds two legend columns above the truss. A spatial study gets
        the square ``(m * 17 / sqrt(2), m * 17 / sqrt(2))``.
    """
    height = study.figure_size_multiplier * _FIGURE_WIDTH_CM / _FIGURE_SHAPE
    if study.definition.node_positions.shape[1] == 3:
        return height * _FIGURE_SHAPE_3D, height
    return height * _FIGURE_SHAPE, height


def movable_node_figure(study: MovableNodeTrussStudy) -> tuple[Figure, Axes]:
    """Create an empty pyplot figure for a movable-node truss.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.

    Returns
    -------
    figure : matplotlib.figure.Figure
        New pyplot figure of :func:`movable_node_figure_size`, created with the shared figure
        style. Pyplot keeps it registered until ``matplotlib.pyplot.close(figure)``, so
        ``matplotlib.pyplot.show()`` can display it.
    axes : matplotlib.axes.Axes
        Orthographic ``Axes3D`` for a spatial study, with the view of
        :func:`movable_node_view_angles`, or the Matplotlib default view when that function
        returns ``None``; two-dimensional axes
        for a planar study.
    """
    width, height = movable_node_figure_size(study)
    with plt.rc_context(figure_style()):
        figure = plt.figure(figsize=(width / 2.54, height / 2.54))
        if study.definition.node_positions.shape[1] == 3:
            axes = cast(Axes3D, figure.add_subplot(projection="3d"))
            angles = movable_node_view_angles(study)
            if angles is not None:
                axes.view_init(elev=angles[1], azim=angles[0])
            # Parallel edges stay parallel, as in the case grid and in DesignOptRs.
            axes.set_proj_type("ortho")
            return figure, axes
        axes = figure.subplots()
        # A drawing to scale is flatter than its layout cell. At the top of the cell, it lies just
        # below the legend; the saved crop then adds the free height as even margins.
        axes.set_anchor("N")
        return figure, axes


def draw_movable_node_figure(
    study: MovableNodeTrussStudy, **layers: Unpack[MovableNodeLayers]
) -> Figure:
    """Create a movable-node truss figure and draw its layers with the shared figure style.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`.
    **layers : MovableNodeLayers
        Keywords of :func:`plot_movable_node_truss`, with its domains.

    Returns
    -------
    matplotlib.figure.Figure
        Pyplot figure of :func:`movable_node_figure` with the drawn truss. Pyplot keeps it
        registered until ``matplotlib.pyplot.close(figure)``.

    Raises
    ------
    ValueError
        As :func:`plot_movable_node_truss` raises. A failed drawing closes the figure.

    Notes
    -----
    Matplotlib copies most style settings into an artist when it creates the artist, so the
    function draws every layer inside the style context of the figure.
    """
    figure, axes = movable_node_figure(study)
    try:
        with plt.rc_context(figure_style()):
            plot_movable_node_truss(axes, study, **layers)
    except BaseException:
        plt.close(figure)
        raise
    return figure


def save_movable_node_figure(
    figure: Figure,
    path: Path,
    study: MovableNodeTrussStudy,
    *,
    rotating_views: bool,
    rotation_video: bool,
) -> tuple[Path, ...]:
    """Save a movable-node truss figure as PNG and, for a spatial study, its rotating view.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure of :func:`movable_node_figure` with a drawn truss.
    path : pathlib.Path
        Base destination path; ``.png`` (and ``.gif`` and the video suffix) replace its suffix.
        Missing parent folders are created.
    study : MovableNodeTrussStudy
        Catalogue entry of the figure.
    rotating_views : bool
        For a spatial study, also save one camera turn as a Graphics Interchange Format (GIF)
        animation, ``<path>.gif``.
    rotation_video : bool
        With a rotating view, also save the same turn as a video. The video needs the external
        program FFmpeg.

    Returns
    -------
    tuple of pathlib.Path
        The written files: the PNG file, then the GIF file and the video file when written.

    Raises
    ------
    RuntimeError
        If a video is requested and FFmpeg is unavailable.

    Notes
    -----
    The figure has the size of :func:`movable_node_figure_size`. A planar truss whose drawing is
    wider than 3:1 keeps the width and gets a 4:1 drawing band plus the legend height; the PNG
    file, at 200 dots
    per inch, is cut to the drawn content, so the legend above the drawing is kept. A spatial
    figure is then padded to a square (see :func:`_shape_frame`). The
    rotation turns the camera, not the structure: 150 frames (5 s at 30 frames per second), from
    the azimuth 10 degrees in steps of 2.4 degrees, at the elevation of the static view, with
    no repeated end frame, and without the zoom of the static view, so that every view fits the
    axes. The camera position of the catalogue is never passed to the
    rotation: it would replace the start azimuth, and an orthographic view has no camera
    distance that it could change. A planar figure gets no rotation.
    """
    width, height = movable_node_figure_size(study)
    planar = [axes for axes in figure.axes if not isinstance(axes, Axes3D)]
    if study.definition.node_positions.shape[1] == 2 and planar:
        # The equal-scale drawing of a long, flat truss takes a 4:1 band, and the legend above
        # it adds its own height (module comment).
        drawn = planar[0].dataLim
        if drawn.width > _LONG_CONTENT_RATIO * drawn.height:
            band = width / _FIGURE_SHAPE_LONG
            set_figure_size(figure, (width, band), units="centimeters")
            figure.draw_without_rendering()
            legend = sum(
                item.get_window_extent().height / figure.dpi * 2.54 for item in figure.legends
            )
            height = band + legend
    set_figure_size(figure, (width, height), units="centimeters")
    # A drawing to scale has no fixed frame: the drawn content and the legend above it set
    # the frame (a spatial scene padded to a square).
    written = save_figure(
        figure, path, formats=("png",), savefig_options={"bbox_inches": _shape_frame(figure)}
    )
    if not rotating_views or study.definition.node_positions.shape[1] != 3:
        return written
    # Other azimuths can show a taller or wider drawing than the static view. Without the zoom,
    # every view of the turn fits the axes.
    axes_3d = cast(Axes3D, figure.axes[0])
    spans = np.ptp([axes_3d.get_xlim(), axes_3d.get_ylim(), axes_3d.get_zlim()], axis=1)
    axes_3d.set_box_aspect(tuple(spans), zoom=1.0)
    rotation = save_gif_video_3d_azimuth_rotation(
        figure,
        path,
        initial_azimuth=ROTATION_INITIAL_AZIMUTH,
        duration=ROTATION_DURATION,
        frames_per_second=ROTATION_FRAMES_PER_SECOND,
        save_gif=True,
        save_video=rotation_video,
    )
    return (*written, *((rotation,) if isinstance(rotation, Path) else rotation))


def _shape_frame(figure: Figure) -> Bbox:
    """Return the drawn content of ``figure``, for a spatial truss padded to a square.

    The frame is the tight bounding box in inches with a 0.1-inch margin, as a tight crop. A
    planar truss keeps this frame, so its saved file has no blank band; its side margins
    shrink so that the frame is not wider than the figure. For a spatial truss (a
    figure with 3-D axes), the width or height then grows, centered, to the square shape: a
    scene wider than the square gets white margins above and below, a taller one at its sides.
    The frame stays inside the figure where the figure is large enough, so a margin can lie on
    one side only.

    A hidden 3-D axes reports its whole square as its tight extent, because its artists are
    clipped to the axes and report no projected extent. The tight bounding box of a spatial
    figure is therefore the box of its drawn (non-white) pixels, so the scene and the legend
    fill the frame.
    """
    # The layout runs first, as it does before a tight crop.
    figure.draw_without_rendering()
    three_d = any(isinstance(axes, Axes3D) for axes in figure.axes)
    if three_d:
        width_px, height_px = (int(np.ceil(size)) for size in figure.bbox.size)
        # Matplotlib ships no type annotations for its compiled Agg renderer.
        renderer = RendererAgg(width_px, height_px, figure.dpi)  # type: ignore[no-untyped-call]
        figure.draw(renderer)
        pixels = np.asarray(renderer.buffer_rgba())  # type: ignore[no-untyped-call]
        rows, columns = np.nonzero(np.any(pixels[..., :3] < 250, axis=2))
        # Pixel rows count from the top; figure inches count from the bottom.
        frame = Bbox.from_extents(
            columns.min() / figure.dpi,
            (height_px - rows.max() - 1) / figure.dpi,
            (columns.max() + 1) / figure.dpi,
            (height_px - rows.min()) / figure.dpi,
        ).padded(0.1)
    else:
        tight = figure.get_tightbbox()
        # The side margins shrink when the content nearly fills the figure width, so the file
        # keeps at most the print width of the figure.
        side = min(0.1, max(0.0, (figure.get_figwidth() - tight.width) / 2.0))
        return Bbox.from_extents(tight.x0 - side, tight.y0 - 0.1, tight.x1 + side, tight.y1 + 0.1)
    target = _FIGURE_SHAPE_3D
    width, height = max(frame.width, frame.height * target), max(frame.height, frame.width / target)
    center_x, center_y = (frame.x0 + frame.x1) / 2.0, (frame.y0 + frame.y1) / 2.0
    x0, y0 = center_x - width / 2.0, center_y - height / 2.0
    # A frame that leaves the figure would make the saved crop move the drawn content, so the
    # frame shifts back inside the figure where the figure is large enough.
    figure_width, figure_height = figure.get_size_inches()
    if width <= figure_width:
        x0 = min(max(x0, 0.0), figure_width - width)
    if height <= figure_height:
        y0 = min(max(y0, 0.0), figure_height - height)
    return Bbox.from_bounds(x0, y0, width, height)


def _has_geometry(artists: object) -> bool:
    """Return whether one region drawing holds any drawn geometry.

    ``artists`` is the return value of :func:`designoptpy.sso.plotting.plot_region`. An empty
    tuple (no grid node inside a two-dimensional region) and a three-dimensional triangle
    collection without triangles hold none.
    """
    if isinstance(artists, tuple):
        return len(artists) > 0
    if isinstance(artists, Poly3DCollection):
        # A 3-D collection projects its paths only when it is drawn, but it keeps one face
        # color per triangle from the start.
        return len(artists.get_facecolor()) > 0
    return True
