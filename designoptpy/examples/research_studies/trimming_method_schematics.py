# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw schematics of planar trimming, corner removal, and hole removal in one to three dimensions.

Run from designoptpy with ``python examples/research_studies/trimming_method_schematics.py``.

Problem. A trimming method removes a rejected design from a candidate region with a cut. The
cut kind sets the shape of the removed part. The study draws each cut kind in the unit domain
``[0, 1]^d`` for ``d = 1, 2, 3``, with the rejected design at ``0.3`` in every coordinate:

- Planar trimming. A plane through the anchor ``a`` splits the domain into two half-spaces.
  The normal ``n`` points into the kept half-space: the cut keeps the points ``x`` with
  ``n . (x - a) >= 0``. :func:`split_box_by_plane` computes both parts of a box exactly.
- Planar trimming with designs, the preferential-direction diagrams. The library trims a fresh
  :class:`~designoptpy.sso.PlanarRegion` with one rejected design, the target, and the study
  draws the cut that it makes (:func:`draw_planar_cut_diagram`). The cut normal points toward
  the accepted designs, and a cut through a rejected design can also remove good designs; the
  diagrams show it.
- Corner removal. An anchor splits the domain into ``2^d`` sub-boxes. A cut removes the open
  orthant from the anchor toward one domain corner: the points where every coordinate is
  strictly above or strictly below the anchor coordinate, as the corner direction of
  :class:`~designoptpy.sso.CornerCut` says (true: above). :func:`corner_box` returns the
  removed sub-box. There are ``2^d`` choices.
- Bounded hole removal. A box of half-size 0.1 around the rejected design is removed. Bounded
  hole removal is shown as a concept for comparison. DesignOptPy has no hole-removal trimming
  method. The caption of each hole figure states this.

The trimming slack ``s`` sets how far the plane moves from the target toward the nearest
accepted design: the anchor moves by ``(1 - s)`` times that gap. At ``s = 1`` the plane passes
through the target, and the inclusive plane keeps it, so the trim makes no cut. The
preferential diagrams therefore use ``trimming_slack=0.5``, the library default, and they mark
the target and the cut anchor apart: the plane passes through the cut anchor.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints,
for each dimension of the preferential diagrams, the target row, the cut anchor, the unit
normal, and the rows outside the trimmed region (marking good designs). It records the console
output in a new ``RESULTS/trimming_method_schematics/<timestamp>`` folder below the current
folder and saves 13 figures: ``planar_1d.png``, ``planar_2d.png``, ``planar_3d.png``,
``planar_preferential_1d.png``, ``planar_preferential_2d.png``,
``planar_preferential_3d.png``, ``corner_1d.png``, ``corner_2d.png``,
``corner_3d_separate.png``, ``corner_3d_overlay.png``, ``hole_1d.png``, ``hole_2d.png``, and
``hole_3d.png``, and ``Results.json``, the settings and the printed values. Then it shows the
figures and waits until their windows close. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and inspect the cuts, or split a box yourself:

>>> import numpy as np
>>> from designoptpy.core.geometry import Box
>>> from examples.research_studies.trimming_method_schematics import split_box_by_plane
>>> kept, removed = split_box_by_plane(Box(np.zeros(2), np.ones(2)), [0.3, 0.3], [1.0, 1.0])
>>> removed.shape
(3, 2)

``run(trimming_slack=0.0, results_folder=None, show_figures=False)`` moves each plane to the
nearest accepted design. See also the example ``simple_examples/trimming_proposals.py``: it
draws the trimming proposals of one target among padding designs at one slack.
"""

from __future__ import annotations

import argparse
import itertools
import math
import numbers
import time
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    ComponentLayout,
    CornerCut,
    PlanarCut,
    PlanarRegion,
    PlanarTrimmingOptions,
    trim_components,
)
from designoptpy.sso.regions import all_corner_directions

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Coordinate of the rejected design (the anchor) in every dimension of the pure schematics.
ANCHOR_COORDINATE: Final[float] = 0.3

#: Half-size of the bounded hole around the rejected design.
HOLE_HALF_SIZE: Final[float] = 0.1

#: Normals of the six two-dimensional planar panels, before normalization.
PLANAR_NORMALS_2D: Final[tuple[tuple[float, float], ...]] = (
    (1, 1),
    (-3, 3),
    (0.5, -0.7),
    (0, 1),
    (1, 0),
    (-1, -1),
)

#: Normals of the six three-dimensional planar panels, before normalization.
PLANAR_NORMALS_3D: Final[tuple[tuple[float, float, float], ...]] = (
    (1, 1, 1),
    (-1, -1, -1),
    (-3, 3, -3),
    (0.5, -0.7, -0.2),
    (0, 1, 0),
    (1, 0, 0),
)

#: Designs of the one-dimensional preferential diagram.
PREFERENTIAL_DESIGNS_1D: Final[tuple[float, ...]] = (
    0.12,
    0.22,
    0.35,
    0.44,
    0.52,
    0.56,
    0.78,
    0.91,
    0.99,
)

#: Labels of the one-dimensional preferential designs: true for good, false for rejected.
PREFERENTIAL_GOOD_1D: Final[tuple[bool, ...]] = (
    True,
    False,
    False,
    True,
    True,
    True,
    False,
    True,
    True,
)

#: Designs of the two-dimensional preferential diagram.
PREFERENTIAL_DESIGNS_2D: Final[tuple[tuple[float, float], ...]] = (
    (0.45, 0.87),
    (0.91, 0.54),
    (0.36, 0.69),
    (0.31, 0.42),
    (0.44, 0.22),
    (0.62, 0.31),
    (0.81, 0.23),
    (0.12, 0.61),
    (0.84, 0.77),
)

#: Labels of the two- and three-dimensional preferential designs.
PREFERENTIAL_GOOD_2D_3D: Final[tuple[bool, ...]] = (
    True,
    True,
    False,
    True,
    True,
    True,
    False,
    True,
    False,
)

#: Opacity of kept regions and of removed regions in the two- and three-dimensional views.
_KEPT_ALPHA: Final = 0.4
_REMOVED_ALPHA: Final = 0.6

#: Camera of every three-dimensional view: elevation 30 degrees, azimuth -127.5 degrees.
_VIEW_ELEVATION: Final = 30.0
_VIEW_AZIMUTH: Final = -127.5


def _checked_real(value: object, name: str) -> float:
    """Return a finite real input as a float.

    Parameters
    ----------
    value : object
        Candidate value.
    name : str
        Keyword name for the error messages.

    Returns
    -------
    float
        The checked value.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (a Boolean is not a number here).
    ValueError
        If ``value`` is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number; received {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; received {number!r}")
    return number


def _unit_box(dimension: int) -> Box:
    """Return the unit domain ``[0, 1]^dimension``.

    Parameters
    ----------
    dimension : int
        Number of coordinates, at least 1.

    Returns
    -------
    Box
        The unit box.
    """
    return Box(np.zeros(dimension), np.ones(dimension))


def _is_full_dimensional(points: FloatArray) -> bool:
    """Return whether points span their whole coordinate space.

    Parameters
    ----------
    points : FloatArray
        Points of shape ``(k, d)``.

    Returns
    -------
    bool
        True when the points hold ``d + 1`` affinely independent rows, so their convex hull
        has a positive ``d``-dimensional volume.
    """
    if points.shape[0] < points.shape[1] + 1:
        return False
    return bool(np.linalg.matrix_rank(points[1:] - points[0], tol=1e-12) == points.shape[1])


def split_box_by_plane(
    box: Box, anchor: ArrayLike, normal: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Return the vertices of the two parts into which a plane splits a box.

    Parameters
    ----------
    box : Box
        Box of dimension ``d`` in ``{1, 2, 3}``.
    anchor : array_like of shape (d,)
        Finite point on the plane.
    normal : array_like of shape (d,)
        Finite, nonzero plane normal. Only its direction matters: it need not have unit
        length, and any positive multiple gives the same parts.

    Returns
    -------
    kept : FloatArray
        Vertices of shape ``(k, d)`` of the kept part
        ``{x in box : normal . (x - anchor) >= 0}``.
    removed : FloatArray
        Vertices of shape ``(m, d)`` of the removed part
        ``{x in box : normal . (x - anchor) <= 0}``.

    Raises
    ------
    ValueError
        If the box dimension is not 1, 2, or 3, ``anchor`` or ``normal`` is not a finite
        vector of shape ``(d,)``, or ``normal`` is zero.

    Notes
    -----
    The function evaluates the signed value ``s = normal . (corner - anchor)`` at the ``2^d``
    box corners. The kept vertices are the corners with ``s >= 0`` plus the point where the
    plane crosses each box edge whose end values have opposite signs,
    ``corner_1 + t (corner_2 - corner_1)`` with ``t = s_1 / (s_1 - s_2)``. The removed vertices
    are the corners with ``s <= 0`` plus the same edge points. Repeated rows are removed, and a
    corner on the plane belongs to both sets. The convex hull of each set is the part, because
    the intersection of a box and a half-space is convex and its vertices are box corners or
    edge crossings. This exact edge intersection replaces a search with sample rays. A side
    with no full-dimensional part, for example a plane through a corner that touches the box
    only there, is still returned; a drawing skips it.

    The function computes ``s`` and the crossings in exact rational arithmetic
    (:class:`fractions.Fraction`). Each float is a ratio of two integers, so the sums,
    products, and quotients have no rounding, underflow, or overflow. Thus each sign of ``s``
    is exact, and each crossing coordinate is rounded once, to the nearest float. The parts
    therefore depend only on the direction of the normal, also for a tiny or huge normal and
    for a box with sides of very different lengths. Floating-point arithmetic can lose a term
    that decides a sign: a product can underflow or overflow, and a sum can absorb a small term
    next to a large one. The exact path stays fast, because a box has at most eight corners and
    twelve edges.
    """
    lower, upper = box.lower, box.upper
    dimension = lower.size
    if dimension not in (1, 2, 3):
        raise ValueError("split_box_by_plane needs a box of one, two, or three coordinates")
    point = np.asarray(anchor, dtype=np.float64)
    direction = np.asarray(normal, dtype=np.float64)
    for name, vector in (("anchor", point), ("normal", direction)):
        if vector.shape != (dimension,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be a finite vector of shape ({dimension},)")
    if not np.any(direction != 0.0):
        raise ValueError("normal must not be zero")
    corners = np.array(list(itertools.product(*zip(lower, upper, strict=True))))
    # Exact rationals: the signs and crossings below carry no rounding error.
    exact_corners = [[Fraction(value) for value in corner] for corner in corners.tolist()]
    exact_anchor = [Fraction(value) for value in point.tolist()]
    exact_normal = [Fraction(value) for value in direction.tolist()]
    signed = [
        sum(
            (
                weight * (coordinate - origin)
                for weight, coordinate, origin in zip(
                    exact_normal, corner, exact_anchor, strict=True
                )
            ),
            start=Fraction(0),
        )
        for corner in exact_corners
    ]
    crossings: list[list[float]] = []
    for first, second in itertools.combinations(range(corners.shape[0]), 2):
        # Two corners form a box edge when they differ in exactly one coordinate.
        if np.count_nonzero(corners[first] != corners[second]) != 1:
            continue
        # The plane crosses the edge when one end value is negative and the other positive.
        if min(signed[first], signed[second]) < 0 < max(signed[first], signed[second]):
            t = signed[first] / (signed[first] - signed[second])
            # float() rounds each exact crossing coordinate once, to the nearest float.
            crossings.append(
                [
                    float(start + t * (end - start))
                    for start, end in zip(exact_corners[first], exact_corners[second], strict=True)
                ]
            )
    edge_points = np.array(crossings, dtype=np.float64).reshape(-1, dimension)
    is_kept = np.array([value >= 0 for value in signed])
    is_removed = np.array([value <= 0 for value in signed])
    kept = np.unique(np.vstack((corners[is_kept], edge_points)), axis=0)
    removed = np.unique(np.vstack((corners[is_removed], edge_points)), axis=0)
    return kept, removed


def corner_box(box: Box, cut: CornerCut) -> Box:
    """Return the part of a box that a corner cut removes.

    Parameters
    ----------
    box : Box
        Box of dimension ``d``.
    cut : CornerCut
        Cut with an anchor of shape ``(d,)``; a true direction entry removes above the anchor.

    Returns
    -------
    Box
        Per axis ``[anchor_j, upper_j]`` for a true direction entry and ``[lower_j, anchor_j]``
        for a false one. The anchor is first clipped to the box, so the result lies in the box.

    Raises
    ------
    ValueError
        If the cut and the box have different dimensions.

    Notes
    -----
    The cut removes the open orthant, without its faces; the closed box returned here has the
    same volume and serves the drawing.
    """
    lower, upper = box.lower, box.upper
    if cut.anchor.shape != lower.shape:
        raise ValueError("cut and box must have the same dimension")
    anchor = np.clip(cut.anchor, lower, upper)
    return Box(
        np.where(cut.corner_direction, anchor, lower),
        np.where(cut.corner_direction, upper, anchor),
    )


@dataclass(frozen=True, slots=True)
class PlanarCutArtists:
    """Hold the artists of one planar cut diagram, one per layer.

    Attributes
    ----------
    kept_region : Artist
        The kept part of the domain.
    removed_region : Artist or None
        The removed part of the domain; None when the removed side has no full-dimensional
        part.
    accepted : Artist
        The good designs.
    rejected : Artist
        The rejected designs.
    target : Artist
        The target rejected design, drawn larger.
    cut_anchor : Artist
        The cut anchor; the plane passes through it.
    normal : Artist
        The normal arrow from the cut anchor into the kept part.
    domain_box : tuple of Artist or None
        The wireframe of the domain box in three dimensions; None in one and two dimensions.
    """

    kept_region: Artist
    removed_region: Artist | None
    accepted: Artist
    rejected: Artist
    target: Artist
    cut_anchor: Artist
    normal: Artist
    domain_box: tuple[Artist, ...] | None


def _draw_part(
    axes: Axes, points: FloatArray, *, color: str, alpha: float, linewidth: float = 3.0
) -> Artist | None:
    """Draw one part of a split box: a thick line, a filled polygon, or a hull surface.

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes for one or two coordinates, three-dimensional axes for three.
    points : FloatArray
        Vertices of the part, shape ``(k, d)``.
    color : str
        Role color of the part.
    alpha : float
        Opacity of a polygon or a hull surface; a one-dimensional line is opaque.
    linewidth : float, default=3.0
        Width of a one-dimensional line in points.

    Returns
    -------
    Artist or None
        The drawn artist, or None when the part is not full-dimensional.
    """
    from matplotlib.colors import to_rgba
    from scipy.spatial import ConvexHull

    from designoptpy.core.plotting.geometry import plot_convex_hull_3d

    if not _is_full_dimensional(points):
        return None
    dimension = points.shape[1]
    if dimension == 1:
        (line,) = axes.plot(
            [points.min(), points.max()],
            [0.0, 0.0],
            color=color,
            linewidth=linewidth,
            solid_capstyle="butt",
        )
        return line
    hull = ConvexHull(points)
    if dimension == 2:
        ordered = points[hull.vertices]
        (polygon,) = axes.fill(
            ordered[:, 0], ordered[:, 1], facecolor=to_rgba(color, alpha), edgecolor="none"
        )
        return polygon
    surface: Artist = plot_convex_hull_3d(
        axes,
        points,
        hull.simplices,
        facecolor=to_rgba(color, alpha),
        edgecolor="none",
    )
    return surface


def _is_3d(axes: Axes) -> bool:
    """Return whether ``axes`` are three-dimensional axes.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes.

    Returns
    -------
    bool
        True for ``mpl_toolkits.mplot3d`` axes.
    """
    return getattr(axes, "name", "") == "3d"


def _hide_ticks(axes: Axes) -> None:
    """Hide the tick marks and tick labels of every axis.

    Parameters
    ----------
    axes : Axes
        Two- or three-dimensional axes.

    Returns
    -------
    None
        No return value.
    """
    axes.set_xticks([])
    axes.set_yticks([])
    if _is_3d(axes):
        axes.set_zticks([])  # type: ignore[attr-defined]


def draw_planar_cut_diagram(
    axes: Axes,
    design_space: Box,
    cut: PlanarCut,
    designs: FloatArray,
    is_good: BoolArray,
    target_index: int,
    *,
    normal_scale: float,
) -> PlanarCutArtists:
    """Draw one planar cut, its designs, its target, and its normal on the caller's axes.

    The function draws, in this order: the kept and the removed part of ``design_space``, the
    good designs (green open circles), the rejected designs (red crosses), the target rejected
    design (a larger red cross), the cut anchor (a grey dot; the plane passes through it), the
    normal arrow from the cut anchor into the kept part, and in three dimensions the wireframe
    of the domain box. One- and two-coordinate designs go on two-dimensional axes (a
    one-coordinate diagram draws at ``y = 0``), three-coordinate designs on three-dimensional
    axes.

    Parameters
    ----------
    axes : Axes
        Caller axes. The function adds artists and never clears or replaces earlier content.
    design_space : Box
        Domain of dimension ``d`` in ``{1, 2, 3}``.
    cut : PlanarCut
        Cut of dimension ``d``. Its ``direction`` is the physical inward normal.
    designs : FloatArray
        Designs of shape ``(n, d)``.
    is_good : BoolArray
        Labels of shape ``(n,)``: true for good designs, false for rejected designs.
    target_index : int
        Zero-based row of the rejected design that the cut was made for.
    normal_scale : float
        Finite, positive length of the normal arrow in design units.

    Returns
    -------
    PlanarCutArtists
        One artist per layer.

    Raises
    ------
    ValueError
        If ``designs`` does not have one, two, or three coordinates
        (``"planar cut diagrams need one, two, or three coordinates"``), the domain or the cut
        has another dimension, ``is_good`` is not a Boolean vector of one entry per design,
        ``target_index`` is not the row of a rejected design, ``normal_scale`` is not finite
        and positive, or the cut keeps no full-dimensional part of ``design_space``.
    TypeError
        If ``target_index`` is not an integer, ``normal_scale`` is not a real number, or the
        axes do not match the dimension: two-dimensional axes for three coordinates, or
        three-dimensional axes for one or two coordinates.

    Notes
    -----
    The diagram shows the half-space of the cut inside ``design_space``. It is a picture of
    one cut, not of the full :class:`~designoptpy.sso.PlanarRegion`: the region membership
    also intersects the cuts with the envelope box of the inside evidence. The function sets
    equal axis scales for two coordinates and a cube box for three, and it hides the ticks. A
    one-coordinate diagram keeps the caller's vertical scale, because its vertical axis holds
    no coordinate.
    """
    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        ITEM_COLORS,
        NEUTRAL_COLOR,
        PHASE_COLOR,
    )
    from designoptpy.sso.box_plotting import plot_box

    rows = np.asarray(designs, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] not in (1, 2, 3):
        raise ValueError("planar cut diagrams need one, two, or three coordinates")
    dimension = rows.shape[1]
    if design_space.lower.size != dimension or cut.anchor.size != dimension:
        raise ValueError("design_space, cut, and designs must have the same dimension")
    labels = np.asarray(is_good)
    if labels.dtype != np.bool_ or labels.shape != (rows.shape[0],):
        raise ValueError("is_good must be a Boolean vector with one entry per design")
    target_index = validate_integer(target_index, "target_index", minimum=0)
    if target_index >= rows.shape[0] or labels[target_index]:
        raise ValueError("target_index must be the row of a rejected design")
    scale = _checked_real(normal_scale, "normal_scale")
    if scale <= 0.0:
        raise ValueError(f"normal_scale must be positive; received {scale!r}")
    if _is_3d(axes) != (dimension == 3):
        raise TypeError(
            "planar cut diagrams need three-dimensional axes for three coordinates and "
            "two-dimensional axes for one or two"
        )
    kept_points, removed_points = split_box_by_plane(design_space, cut.anchor, cut.direction)
    if not _is_full_dimensional(kept_points):
        raise ValueError("the cut keeps no full-dimensional part of design_space")
    kept_region = _draw_part(axes, kept_points, color=ITEM_COLORS[1], alpha=_KEPT_ALPHA)
    assert kept_region is not None
    # The removed part comes second, so a three-dimensional view without depth sorting shows
    # it over the kept part.
    removed_region = _draw_part(axes, removed_points, color=PHASE_COLOR, alpha=_REMOVED_ALPHA)

    def coordinates(points: FloatArray) -> list[FloatArray]:
        """Return the plotted coordinate arrays of points: ``y = 0`` for one coordinate.

        Parameters
        ----------
        points : FloatArray
            Points of shape ``(k, d)``.

        Returns
        -------
        list of FloatArray
            Two arrays for ``d`` in ``{1, 2}``, three for ``d = 3``.
        """
        if dimension == 1:
            return [points[:, 0], np.zeros(points.shape[0])]
        return [points[:, index] for index in range(dimension)]

    (accepted,) = axes.plot(
        *coordinates(rows[labels]),
        linestyle="none",
        marker="o",
        markersize=8,
        markerfacecolor="none",
        markeredgewidth=2.0,
        color=GOOD_COLOR,
    )
    (rejected,) = axes.plot(
        *coordinates(rows[~labels]),
        linestyle="none",
        marker="x",
        markersize=8,
        markeredgewidth=2.0,
        color=BAD_COLOR,
    )
    (target,) = axes.plot(
        *coordinates(rows[[target_index]]),
        linestyle="none",
        marker="x",
        markersize=12,
        markeredgewidth=3.0,
        color=BAD_COLOR,
    )
    (cut_anchor,) = axes.plot(
        *coordinates(cut.anchor[None, :]),
        linestyle="none",
        marker="o",
        markersize=5,
        color=NEUTRAL_COLOR,
    )
    arrow = scale * cut.direction / np.linalg.norm(cut.direction)
    domain_box: tuple[Artist, ...] | None = None
    if dimension == 3:
        normal: Artist = axes.quiver(*cut.anchor, *arrow, color=NEUTRAL_COLOR, linewidth=2.0)
        domain_box = plot_box(axes, design_space, color=NEUTRAL_COLOR, alpha=0.0, line_width=0.5)
        axes.view_init(elev=_VIEW_ELEVATION, azim=_VIEW_AZIMUTH)  # type: ignore[attr-defined]
        axes.set_box_aspect((1.0, 1.0, 1.0))  # type: ignore[arg-type]
    else:
        start = coordinates(cut.anchor[None, :])
        vector = (arrow[0], 0.0) if dimension == 1 else (arrow[0], arrow[1])
        # A quiver lies below lines by default; z-order 3 draws the arrow over a region bar.
        normal = axes.quiver(
            *start,
            *vector,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=NEUTRAL_COLOR,
            width=0.006,
            zorder=3,
        )
        if dimension == 2:
            axes.set_aspect("equal")
    _hide_ticks(axes)
    return PlanarCutArtists(
        kept_region=kept_region,
        removed_region=removed_region,
        accepted=accepted,
        rejected=rejected,
        target=target,
        cut_anchor=cut_anchor,
        normal=normal,
        domain_box=domain_box,
    )


@dataclass(frozen=True, slots=True, eq=False)
class TrimmingSchematics(ImmutableArrayRecord):
    """Store the designs and the cuts of the three preferential-direction diagrams.

    Attributes
    ----------
    preferential_designs : tuple of FloatArray
        Designs of shape ``(9, 1)``, ``(9, 2)``, and ``(9, 3)``.
    preferential_good : tuple of BoolArray
        Labels of shape ``(9,)`` per dimension: true for good, false for rejected.
    preferential_targets : tuple of int
        First rejected row per dimension, the target of the cut.
    preferential_cuts : tuple of PlanarCut
        The cut that the library made for each target.
    """

    preferential_designs: tuple[FloatArray, FloatArray, FloatArray]
    preferential_good: tuple[BoolArray, BoolArray, BoolArray]
    preferential_targets: tuple[int, int, int]
    preferential_cuts: tuple[PlanarCut, PlanarCut, PlanarCut]


def _preferential_cut(
    designs: FloatArray, is_good: BoolArray, target: int, slack: float
) -> tuple[PlanarCut, BoolArray]:
    """Trim a fresh planar region with one target and return its cut and membership.

    Parameters
    ----------
    designs : FloatArray
        Designs of shape ``(n, d)`` in ``[0, 1]^d``.
    is_good : BoolArray
        Labels of shape ``(n,)``.
    target : int
        Row of the rejected design to remove.
    slack : float
        Trimming slack in ``[0, 1)``.

    Returns
    -------
    cut : PlanarCut
        The only cut of the trimmed region.
    inside : BoolArray
        Membership of each design in the trimmed region, shape ``(n,)``.

    Raises
    ------
    RuntimeError
        If the trim makes no cut.
    """
    dimension = designs.shape[1]
    region = PlanarRegion(
        _unit_box(dimension), trimming_options=PlanarTrimmingOptions(trimming_slack=slack)
    )
    layout = ComponentLayout((np.arange(dimension),), dimension)
    trimmed = trim_components(designs, is_good, np.array([target]), [region], layout).regions[0]
    assert isinstance(trimmed, PlanarRegion)
    if not trimmed.cuts:
        raise RuntimeError(
            f"trimming with trimming_slack {slack!r} made no cut in {dimension} dimension(s)"
        )
    return trimmed.cuts[0], trimmed.classify(designs).is_inside


def run(
    *,
    trimming_slack: float = 0.5,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> TrimmingSchematics:
    """Make the preferential cuts, print them, and draw the 13 schematics.

    For each dimension, the function trims a fresh planar region of the unit domain with the
    first rejected design as the only target, so the region holds exactly the cut made for it.
    The one- and two-dimensional designs are fixed; the nine three-dimensional designs are a
    Latin hypercube sample of ``[0, 1]^3``.

    Parameters
    ----------
    trimming_slack : float, default=0.5
        Trimming slack of the preferential cuts; a real number in ``[0, 1)``.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the three-dimensional designs, converted once with
        ``numpy.random.default_rng``. An integer seed gives reproducible designs. A Generator
        is used directly and advances. None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/trimming_method_schematics/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, the 13 figures, and
        ``Results.json`` with the settings and the printed cuts. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    TrimmingSchematics
        Designs, labels, targets, and cuts of the three preferential diagrams.

    Raises
    ------
    TypeError
        If ``trimming_slack`` is not a real number, ``show_figures`` or ``keep_figures`` is
        not a Boolean, or ``numpy.random.default_rng`` rejects the type of ``rng``.
    ValueError
        If ``trimming_slack`` is not finite or lies outside ``[0, 1)``, or
        ``numpy.random.default_rng`` rejects the value of ``rng``. These checks run before the
        run folder is created.
    RuntimeError
        If a trim with a slack below 1 still makes no cut.

    Notes
    -----
    At slack 1 the inclusive plane keeps its target, so no cut exists to draw; the function
    rejects that value before the run folder exists. The default run prints the targets 1, 2,
    and 2 (zero-based rows); the one-dimensional cut at 0.33 also removes the good design
    0.12, and the two-dimensional cut also removes the good design ``(0.12, 0.61)``. The
    removed rows are the rows outside the trimmed region. A figure that fails to draw or save
    is closed before the error propagates.
    """
    slack = _checked_real(trimming_slack, "trimming_slack")
    if not 0.0 <= slack < 1.0:
        raise ValueError(
            "trimming_slack must lie in [0, 1): at slack 1 the inclusive plane keeps the "
            "target, so no cut exists to draw"
        )
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    # An invalid seed fails here, before the run folder exists.
    generator = np.random.default_rng(rng)
    seed = rng if isinstance(rng, int) and not isinstance(rng, bool) else None
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trimming_method_schematics", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        designs = (
            np.array(PREFERENTIAL_DESIGNS_1D)[:, None],
            np.array(PREFERENTIAL_DESIGNS_2D),
            latin_hypercube_sample(_unit_box(3), 9, rng=generator),
        )
        labels = (
            np.array(PREFERENTIAL_GOOD_1D),
            np.array(PREFERENTIAL_GOOD_2D_3D),
            np.array(PREFERENTIAL_GOOD_2D_3D),
        )
        targets: list[int] = []
        cuts: list[PlanarCut] = []
        records: list[dict[str, object]] = []
        for rows, good in zip(designs, labels, strict=True):
            target = int(np.flatnonzero(~good)[0])
            cut, inside = _preferential_cut(rows, good, target, slack)
            targets.append(target)
            cuts.append(cut)
            unit_normal = cut.direction / np.linalg.norm(cut.direction)
            removed = np.flatnonzero(~inside)
            marked = ", ".join(f"{row}{' (good)' if good[row] else ''}" for row in removed)
            print(
                f"{rows.shape[1]}D: target row {target}, cut anchor "
                f"{np.array2string(cut.anchor, precision=5)}, unit normal "
                f"{np.array2string(unit_normal, precision=5)}, removed rows {marked}",
                flush=True,
            )
            records.append(
                {
                    "dimension": rows.shape[1],
                    "target_row": target,
                    "cut_anchor": cut.anchor,
                    "unit_normal": unit_normal,
                    "removed_rows": removed,
                }
            )
        schematics = TrimmingSchematics(
            preferential_designs=designs,
            preferential_good=labels,
            preferential_targets=(targets[0], targets[1], targets[2]),
            preferential_cuts=(cuts[0], cuts[1], cuts[2]),
        )
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style

            # plt.ioff() keeps an interactive session from showing the figures before the
            # show step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for stem, size, draw in _figure_plan(schematics):
                        figure = plt.figure(figsize=size)
                        figures.append(figure)
                        draw(figure)
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(figure, archive.path / f"{stem}.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="trimming_method_schematics",
                elapsed_seconds=elapsed,
                settings={"trimming_slack": slack, "seed": seed},
                results={"preferential_cuts": records},
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return schematics


def _legend(figure: Figure, entries: list[str], *, one_dimensional: bool = False) -> None:
    """Add one legend below the panels with proxies for the named roles.

    Parameters
    ----------
    figure : Figure
        Figure that receives the legend.
    entries : list of str
        Legend labels in order. Known labels get the proxy of their role: a kept or removed
        region, a normal vector, a removed design, or one of the diagram layers.
    one_dimensional : bool, default=False
        Draw region proxies as thick lines, as the one-dimensional views draw the regions.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A region surface, a polygon, and an arrow have no clean legend glyph of their own in every
    view, so every entry uses a proxy artist without data.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        ITEM_COLORS,
        NEUTRAL_COLOR,
        PHASE_COLOR,
    )

    def region(color: str, alpha: float) -> Artist:
        """Return the proxy of a region in the role color ``color``.

        Parameters
        ----------
        color : str
            Role color.
        alpha : float
            Opacity of a filled region.

        Returns
        -------
        Artist
            A thick line for one-dimensional views, else a filled patch.
        """
        if one_dimensional:
            return Line2D([], [], color=color, linewidth=3.0)
        return Patch(facecolor=color, alpha=alpha)

    def arrow(color: str) -> Artist:
        """Return a proxy that shows an arrow glyph in ``color``.

        Parameters
        ----------
        color : str
            Arrow color.

        Returns
        -------
        Artist
            A ``Line2D`` without data whose marker is a right arrow.
        """
        return Line2D([], [], color=color, marker=r"$\rightarrow$", markersize=14, linestyle="none")

    proxies: dict[str, Artist] = {
        "kept region": region(ITEM_COLORS[1], _KEPT_ALPHA),
        "removed region": region(PHASE_COLOR, _REMOVED_ALPHA),
        "removed region (hole)": region(PHASE_COLOR, _REMOVED_ALPHA),
        "normal vector (points into the kept region)": arrow(ITEM_COLORS[3]),
        "removed design": Line2D(
            [], [], linestyle="none", marker="x", markersize=8, markeredgewidth=2, color=BAD_COLOR
        ),
        "accepted designs": Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=8,
            markerfacecolor="none",
            markeredgewidth=2,
            color=GOOD_COLOR,
        ),
        "rejected designs": Line2D(
            [], [], linestyle="none", marker="x", markersize=8, markeredgewidth=2, color=BAD_COLOR
        ),
        "target rejected design": Line2D(
            [], [], linestyle="none", marker="x", markersize=12, markeredgewidth=3, color=BAD_COLOR
        ),
        "cut anchor (the plane passes through it)": Line2D(
            [], [], linestyle="none", marker="o", markersize=5, color=NEUTRAL_COLOR
        ),
        "cut normal (points into the kept region)": arrow(NEUTRAL_COLOR),
        "design domain": Line2D([], [], color=NEUTRAL_COLOR, linewidth=0.5),
    }
    figure.legend(
        [proxies[entry] for entry in entries],
        entries,
        loc="outside lower center",
        ncols=2,
        fontsize="small",
    )


def _removed_design(axes: Axes, point: FloatArray) -> None:
    """Mark the rejected design of a pure schematic with the bad marker.

    Parameters
    ----------
    axes : Axes
        Two- or three-dimensional axes.
    point : FloatArray
        Plotted coordinates of the design: two values on two-dimensional axes, three on
        three-dimensional axes.

    Returns
    -------
    None
        No return value.
    """
    from designoptpy.core.plotting.style import BAD_COLOR

    axes.plot(
        *[[value] for value in point],
        linestyle="none",
        marker="x",
        markersize=10,
        markeredgewidth=2.0,
        color=BAD_COLOR,
    )


def _finish_3d(axes: Axes) -> None:
    """Set the view of a three-dimensional schematic of the unit domain.

    Parameters
    ----------
    axes : Axes
        Three-dimensional axes.

    Returns
    -------
    None
        No return value. The function sets the limits ``[0, 1]`` on every axis, a cube box,
        the camera, and hidden axes, and it draws the artists in the order added.

    Notes
    -----
    Each box drawing rescales the axes to its own box, so the limits are set at the end.
    Three-dimensional axes normally sort artists by depth, which hides the rejected design and
    the arrow inside the translucent parts. Drawing in the order added keeps the marker, the
    arrow, and a removed part drawn last on top.
    """
    for setter in (axes.set_xlim, axes.set_ylim, axes.set_zlim):  # type: ignore[attr-defined]
        setter(0.0, 1.0)
    axes.set_box_aspect((1.0, 1.0, 1.0))  # type: ignore[arg-type]
    axes.view_init(elev=_VIEW_ELEVATION, azim=_VIEW_AZIMUTH)  # type: ignore[attr-defined]
    axes.computed_zorder = False  # type: ignore[attr-defined]
    axes.set_axis_off()


def _draw_rows_1d(
    axes: Axes, rows: list[tuple[float, list[tuple[float, float]], list[tuple[float, float]]]]
) -> None:
    """Draw one-dimensional kept and removed segments on horizontal rows.

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes.
    rows : list of tuple
        ``(y, kept, removed)`` per row; ``kept`` and ``removed`` list ``(start, stop)``
        segments of ``[0, 1]``.

    Returns
    -------
    None
        No return value. The function also marks the rejected design on each row and hides
        the ticks.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS, PHASE_COLOR

    for y, kept, removed in rows:
        for segments, color in ((removed, PHASE_COLOR), (kept, ITEM_COLORS[1])):
            for start, stop in segments:
                axes.plot([start, stop], [y, y], color=color, linewidth=3.0, solid_capstyle="butt")
        _removed_design(axes, np.array([ANCHOR_COORDINATE, y]))
    axes.set_xlim(-0.02, 1.02)
    _hide_ticks(axes)


def _draw_planar_1d(figure: Figure) -> None:
    """Draw the two orientations of a one-dimensional planar cut.

    Parameters
    ----------
    figure : Figure
        Empty figure.

    Returns
    -------
    None
        No return value.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS

    axes = figure.subplots()
    a = ANCHOR_COORDINATE
    _draw_rows_1d(axes, [(-1.0, [(0.0, a)], [(a, 1.0)]), (1.0, [(a, 1.0)], [(0.0, a)])])
    # A quiver lies below lines by default; z-order 3 draws the arrow over the region bars.
    axes.quiver(
        [a, a],
        [-1.0, 1.0],
        [-0.15, 0.15],
        [0.0, 0.0],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=ITEM_COLORS[3],
        width=0.006,
        zorder=3,
    )
    axes.set_ylim(-2.0, 2.0)
    _legend(
        figure,
        [
            "removed region",
            "kept region",
            "normal vector (points into the kept region)",
            "removed design",
        ],
        one_dimensional=True,
    )


def _normal_title(normal: tuple[float, ...]) -> str:
    """Return a panel title that states an unnormalized normal, for example ``$n = (1, 1)$``.

    Parameters
    ----------
    normal : tuple of float
        Normal before normalization.

    Returns
    -------
    str
        Math text; math text draws the minus sign of a negative entry.
    """
    return "$n = (" + ", ".join(f"{value:g}" for value in normal) + ")$"


def _draw_planar_panels(figure: Figure, normals: tuple[tuple[float, ...], ...]) -> None:
    """Draw one planar cut per normal through the anchor ``0.3`` of the unit domain.

    Parameters
    ----------
    figure : Figure
        Empty figure.
    normals : tuple of tuple of float
        Six normals of two or three coordinates, before normalization.

    Returns
    -------
    None
        No return value. Two-coordinate panels draw filled polygons and an arrow of length
        0.2; three-coordinate panels draw hull surfaces and an arrow of length 0.3.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS, PHASE_COLOR

    dimension = len(normals[0])
    domain = _unit_box(dimension)
    anchor = np.full(dimension, ANCHOR_COORDINATE)
    panels = figure.subplots(3, 2, subplot_kw={"projection": "3d" if dimension == 3 else None})
    for axes, normal in zip(panels.flat, normals, strict=True):
        unit = np.array(normal, dtype=np.float64) / np.linalg.norm(normal)
        kept, removed = split_box_by_plane(domain, anchor, unit)
        _draw_part(axes, kept, color=ITEM_COLORS[1], alpha=_KEPT_ALPHA)
        _draw_part(axes, removed, color=PHASE_COLOR, alpha=_REMOVED_ALPHA)
        _removed_design(axes, anchor)
        if dimension == 3:
            arrow = 0.3 * unit
            axes.quiver(*anchor, *arrow, color=ITEM_COLORS[3], linewidth=2.0)
            _finish_3d(axes)
        else:
            arrow = 0.2 * unit
            axes.quiver(
                anchor[0],
                anchor[1],
                arrow[0],
                arrow[1],
                angles="xy",
                scale_units="xy",
                scale=1,
                color=ITEM_COLORS[3],
                width=0.012,
            )
            axes.set_xlim(0.0, 1.0)
            axes.set_ylim(0.0, 1.0)
            axes.set_aspect("equal")
            _hide_ticks(axes)
        axes.set_title(_normal_title(normal), fontsize="medium")
    _legend(
        figure,
        [
            "removed region",
            "kept region",
            "normal vector (points into the kept region)",
            "removed design",
        ],
    )


def _draw_preferential(
    figure: Figure, schematics: TrimmingSchematics, index: int, normal_scale: float
) -> None:
    """Draw the preferential-direction diagram of one dimension.

    Parameters
    ----------
    figure : Figure
        Empty figure.
    schematics : TrimmingSchematics
        Designs and cuts of the run.
    index : int
        Zero-based index of the dimension: 0, 1, or 2 for one, two, or three coordinates.
    normal_scale : float
        Length of the normal arrow.

    Returns
    -------
    None
        No return value.
    """
    dimension = index + 1
    axes = figure.subplots(subplot_kw={"projection": "3d" if dimension == 3 else None})
    artists = draw_planar_cut_diagram(
        axes,
        _unit_box(dimension),
        schematics.preferential_cuts[index],
        schematics.preferential_designs[index],
        schematics.preferential_good[index],
        schematics.preferential_targets[index],
        normal_scale=normal_scale,
    )
    if dimension == 1:
        axes.set_xlim(-0.02, 1.02)
        axes.set_ylim(-0.5, 0.5)
    elif dimension == 2:
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
    else:
        _finish_3d(axes)
    entries = ["kept region"]
    if artists.removed_region is not None:
        entries.insert(0, "removed region")
    entries += [
        "accepted designs",
        "rejected designs",
        "target rejected design",
        "cut anchor (the plane passes through it)",
        "cut normal (points into the kept region)",
    ]
    if artists.domain_box is not None:
        entries.append("design domain")
    _legend(figure, entries, one_dimensional=dimension == 1)


def _draw_corner_1d(figure: Figure) -> None:
    """Draw the two corner directions of a one-dimensional corner cut.

    Parameters
    ----------
    figure : Figure
        Empty figure.

    Returns
    -------
    None
        No return value. The lower row removes above the anchor, the upper row below it.
    """
    axes = figure.subplots()
    domain = _unit_box(1)
    rows: list[tuple[float, list[tuple[float, float]], list[tuple[float, float]]]] = []
    for y, direction in ((-1.0, True), (1.0, False)):
        cut = CornerCut(np.array([ANCHOR_COORDINATE]), np.array([direction]))
        removed = corner_box(domain, cut)
        kept = corner_box(domain, CornerCut(cut.anchor, ~cut.corner_direction))
        rows.append(
            (
                y,
                [(float(kept.lower[0]), float(kept.upper[0]))],
                [(float(removed.lower[0]), float(removed.upper[0]))],
            )
        )
    _draw_rows_1d(axes, rows)
    axes.set_ylim(-2.0, 2.0)
    _legend(figure, ["kept region", "removed region", "removed design"], one_dimensional=True)


def _draw_corner_2d(figure: Figure) -> None:
    """Draw the four corner directions of a two-dimensional corner cut.

    Parameters
    ----------
    figure : Figure
        Empty figure.

    Returns
    -------
    None
        No return value. The panel at row ``r`` (0 at the top) and column ``c`` (0 at the left)
        removes the corner with the direction ``(c == 1, r == 0)``, so the position of the
        panel equals the position of the removed corner.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS, PHASE_COLOR
    from designoptpy.sso.box_plotting import plot_box

    domain = _unit_box(2)
    anchor = np.full(2, ANCHOR_COORDINATE)
    panels = figure.subplots(2, 2)
    for row, column in itertools.product(range(2), range(2)):
        axes = panels[row, column]
        removed_direction = np.array([column == 1, row == 0])
        for direction in all_corner_directions(2):
            part = corner_box(domain, CornerCut(anchor, direction))
            is_removed = bool(np.array_equal(direction, removed_direction))
            plot_box(
                axes,
                part,
                color=PHASE_COLOR if is_removed else ITEM_COLORS[1],
                alpha=_REMOVED_ALPHA if is_removed else _KEPT_ALPHA,
                edgecolor="none",
            )
        _removed_design(axes, anchor)
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        axes.set_aspect("equal")
        _hide_ticks(axes)
    _legend(figure, ["kept region", "removed region", "removed design"])


def _signs_title(direction: BoolArray) -> str:
    """Return a corner direction as a math-text title of signs, for example ``$(-, -, +)$``.

    Parameters
    ----------
    direction : BoolArray
        Corner direction; true (``+``) removes above the anchor.

    Returns
    -------
    str
        Math text with one sign per coordinate.
    """
    return "$(" + ", ".join("+" if entry else "-" for entry in direction) + ")$"


def _draw_corner_3d(figure: Figure, *, overlay: bool) -> None:
    """Draw the eight corner directions of a three-dimensional corner cut.

    Parameters
    ----------
    figure : Figure
        Empty figure.
    overlay : bool
        False draws all eight sub-boxes, the removed one grey. True draws the whole domain,
        enlarged by 0.001 per face, as kept, and then the removed sub-box over it.

    Returns
    -------
    None
        No return value. Panel ``k`` (row-major) removes ``all_corner_directions(3)[k]``.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS, PHASE_COLOR
    from designoptpy.sso.box_plotting import plot_box

    domain = _unit_box(3)
    anchor = np.full(3, ANCHOR_COORDINATE)
    directions = all_corner_directions(3)
    panels = figure.subplots(4, 2, subplot_kw={"projection": "3d"})
    for axes, removed_direction in zip(panels.flat, directions, strict=True):
        removed = corner_box(domain, CornerCut(anchor, removed_direction))
        if overlay:
            # The slightly larger kept box keeps its faces from coinciding with the removed
            # box faces on the domain boundary.
            enlarged = Box(domain.lower - 0.001, domain.upper + 0.001)
            plot_box(axes, enlarged, color=ITEM_COLORS[1], alpha=_KEPT_ALPHA, line_width=0.5)
        else:
            for direction in directions:
                if not np.array_equal(direction, removed_direction):
                    plot_box(
                        axes,
                        corner_box(domain, CornerCut(anchor, direction)),
                        color=ITEM_COLORS[1],
                        alpha=_KEPT_ALPHA,
                        line_width=0.5,
                    )
        plot_box(axes, removed, color=PHASE_COLOR, alpha=_REMOVED_ALPHA, line_width=0.5)
        _removed_design(axes, anchor)
        _finish_3d(axes)
        axes.set_title(_signs_title(removed_direction), fontsize="medium")
    _legend(figure, ["kept region", "removed region", "removed design"])


def _draw_hole(figure: Figure, dimension: int) -> None:
    """Draw a bounded hole of half-size 0.1 around the rejected design.

    Parameters
    ----------
    figure : Figure
        Empty figure.
    dimension : int
        Number of coordinates, 1, 2, or 3.

    Returns
    -------
    None
        No return value. The hole is a concept for comparison; DesignOptPy has no hole-removal
        trimming method. A caption above the view states this, so a saved figure carries the
        notice.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS, PHASE_COLOR
    from designoptpy.sso.box_plotting import plot_box

    figure.suptitle(
        "Bounded hole removal is shown as a concept for comparison.\n"
        "DesignOptPy has no hole-removal trimming method.",
        fontsize="medium",
    )
    low = ANCHOR_COORDINATE - HOLE_HALF_SIZE
    high = ANCHOR_COORDINATE + HOLE_HALF_SIZE
    if dimension == 1:
        axes = figure.subplots()
        _draw_rows_1d(axes, [(0.0, [(0.0, low), (high, 1.0)], [(low, high)])])
        axes.set_ylim(-1.0, 1.0)
        _legend(
            figure,
            ["kept region", "removed region (hole)", "removed design"],
            one_dimensional=True,
        )
        return
    axes = figure.subplots(subplot_kw={"projection": "3d" if dimension == 3 else None})
    anchor = np.full(dimension, ANCHOR_COORDINATE)
    hole = Box(np.full(dimension, low), np.full(dimension, high))
    if dimension == 3:
        plot_box(axes, _unit_box(3), color=ITEM_COLORS[1], alpha=_KEPT_ALPHA, line_width=0.5)
        plot_box(axes, hole, color=PHASE_COLOR, alpha=_REMOVED_ALPHA, line_width=0.5)
        _removed_design(axes, anchor)
        _finish_3d(axes)
    else:
        plot_box(axes, _unit_box(2), color=ITEM_COLORS[1], alpha=_KEPT_ALPHA, edgecolor="none")
        plot_box(axes, hole, color=PHASE_COLOR, alpha=_REMOVED_ALPHA, edgecolor="none")
        _removed_design(axes, anchor)
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        axes.set_aspect("equal")
        _hide_ticks(axes)
    _legend(figure, ["kept region", "removed region (hole)", "removed design"])


def _figure_plan(
    schematics: TrimmingSchematics,
) -> list[tuple[str, tuple[float, float], Callable[[Figure], None]]]:
    """Return the file stem, the size in inches, and the drawing function of each figure.

    Parameters
    ----------
    schematics : TrimmingSchematics
        Designs and cuts of the run.

    Returns
    -------
    list of tuple
        ``(stem, (width, height), draw)`` per figure, in the order of the module docstring.
        ``draw(figure)`` draws into an empty figure.
    """
    return [
        ("planar_1d", (6.4, 2.4), _draw_planar_1d),
        ("planar_2d", (6.4, 8.5), lambda figure: _draw_planar_panels(figure, PLANAR_NORMALS_2D)),
        ("planar_3d", (6.4, 9.5), lambda figure: _draw_planar_panels(figure, PLANAR_NORMALS_3D)),
        (
            "planar_preferential_1d",
            (6.4, 1.6),
            lambda figure: _draw_preferential(figure, schematics, 0, 0.1),
        ),
        (
            "planar_preferential_2d",
            (4.8, 4.8),
            lambda figure: _draw_preferential(figure, schematics, 1, 0.2),
        ),
        (
            "planar_preferential_3d",
            (4.8, 4.8),
            lambda figure: _draw_preferential(figure, schematics, 2, 0.3),
        ),
        ("corner_1d", (6.4, 2.4), _draw_corner_1d),
        ("corner_2d", (6.4, 6.4), _draw_corner_2d),
        ("corner_3d_separate", (6.4, 11.0), lambda figure: _draw_corner_3d(figure, overlay=False)),
        ("corner_3d_overlay", (6.4, 11.0), lambda figure: _draw_corner_3d(figure, overlay=True)),
        ("hole_1d", (6.4, 2.4), lambda figure: _draw_hole(figure, 1)),
        ("hole_2d", (6.4, 4.8), lambda figure: _draw_hole(figure, 2)),
        ("hole_3d", (6.4, 4.8), lambda figure: _draw_hole(figure, 3)),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Draw schematics of planar trimming, corner removal, and hole removal, record the "
            "run below RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
