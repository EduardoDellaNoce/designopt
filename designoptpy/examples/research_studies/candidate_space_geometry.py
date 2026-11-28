# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the geometry of candidate regions: hull growth, corner growth, scores, trimming order.

Run from designoptpy with ``python examples/research_studies/candidate_space_geometry.py``.

Problem. A candidate region of a component SSO search is a region of the design space that
holds the accepted designs and excludes the rejected ones. The search grows the region and
trims it again. This study draws what the library computes for three region types on the
design domain ``[-1, 2]^2``, with designs in ``[0, 1]^2``:

1. A convex-hull region (:class:`~designoptpy.sso.ConvexHullRegion`) fitted to the first
   ``n_defining_designs`` of ``n_hull_designs`` uniform random designs, its membership, its
   growth, and its score field.
2. A planar-trimming region (:class:`~designoptpy.sso.PlanarRegion`) trimmed by the designs
   outside the hull, and its score field.
3. A corner-removal region (:class:`~designoptpy.sso.CornerRemovalRegion`) trimmed by five
   rejected designs of 30 fixed designs, its growth, and its score field.
4. Two convex-hull regions on ``[0, 1]^2`` trimmed by the same 13 rejected designs of the fixed
   designs in two orders, the listed order and a shuffled order.

Data. The 30 fixed designs come from
``data/candidate_space_geometry/candidate_space_designs.csv`` next to this module. The
rejected rows of parts 3 and 4 are chosen by row number, so the designs are fixed data, not a
random draw. Part 1 draws its designs from the seeded stream ``rng``.

Theory.

- Convex hull: the smallest convex set that contains the designs. A design is inside when it
  lies on the inner side of every facet half-space. The hull score is the largest facet
  deficit, combined with the score of the outer box; it is at most zero inside.
- Hull growth: every hull vertex moves away from the vertex centroid by ``growth_rate`` times
  the domain width, and the move stops at the first domain face. The hull is then fitted to the
  old and the moved vertices, so it contains the old hull. Designs inside the hull add no
  geometry, so they get no growth vector. :func:`hull_expansion_vectors` computes the vectors
  of this rule for drawing.
- Planar trimming: each cut keeps one half-space. The trimmed region is the intersection of
  the cuts with the envelope box of the inside evidence.
- Corner removal: each cut removes one open orthant from its anchor: the points where every
  coordinate is strictly above or strictly below the anchor coordinate, as the cut direction
  says. Growth moves the anchors outward. A cut can remove good designs as well;
  ``corner_removal.png`` marks them. A moved cut that no longer removes domain interior is
  dropped, so a large growth rate can change the cut list.
- Trimming order: the trimming search is greedy. It makes the best cut for each rejected design
  in turn, so another order can give another region. ``TrimmingPasses.FULL`` repeats each order
  with every viable anchor, but it does not search every cut sequence.
- Score contours: the score ranks designs; membership (a score of at most zero) decides inside
  or outside.

Adaptations. The planar and corner regions use ``trimming_slack=0.5``, the library default. At
slack 1 the plane passes through the rejected design, and the inclusive plane keeps it, so a
planar proposal cannot remove it and the trimming adds no cut.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
the hull membership and growth, the planar cuts, the corner cuts and the good designs that they
remove, the anchor displacements of corner growth, and the good designs that each trimming
order keeps. It records the console output in a new
``RESULTS/candidate_space_geometry/<timestamp>`` folder below the current folder and saves eight
figures: ``hull_membership.png``, ``hull_growth.png``, ``hull_score.png``,
``planar_score.png``, ``corner_removal.png``, ``corner_growth.png``, ``corner_score.png``, and
``trimming_order.png``, and ``Results.json``, the settings and the printed values. Then it
shows the figures and waits until their windows close. ``results_folder=None``, or the script
option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens no window.

The default score grids have 1000 by 1000 points. :data:`FAST_FIRST_RUN` uses 201 by 201
points: ``run(**FAST_FIRST_RUN)`` or ``python candidate_space_geometry.py --fast-first-run``.
A coarser grid draws coarser contours and boundaries; it changes no printed number.

Interactive path. Import the module and inspect the regions without figures:

>>> from examples.research_studies.candidate_space_geometry import run
>>> geometry = run(results_folder=None, show_figures=False)  # doctest: +SKIP

Change ``corner_growth_rate`` to 0.5 and watch growth drop two corner cuts. Compare
``geometry.order_regions``: both regions exclude every rejected design but keep different good
designs. See also the example ``simple_examples/candidate_region_growth_and_update.py``: it
fits, grows, and updates planar and hull regions inside a search loop.
"""

from __future__ import annotations

import argparse
import math
import numbers
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.grid import compute_design_space_grid_value
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    ComponentLayout,
    ConvexHullRegion,
    CornerRemovalRegion,
    CornerTrimmingOptions,
    PlanarRegion,
    PlanarTrimmingOptions,
    TrimmingPasses,
    trim_components,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from designoptpy.sso import CandidateRegion

#: Zero-based rows of the fixed designs that are rejected in the corner-removal part.
CORNER_REJECTED_ROWS: Final[tuple[int, ...]] = (9, 11, 21, 27, 29)

#: Zero-based rows of the 13 rejected designs of the trimming-order part, in the listed order.
ORDER_LISTED: Final[tuple[int, ...]] = (22, 25, 10, 17, 3, 4, 11, 13, 1, 0, 20, 23, 16)

#: The same 13 rows in a shuffled order.
ORDER_SHUFFLED: Final[tuple[int, ...]] = (16, 1, 10, 22, 17, 13, 4, 20, 23, 11, 25, 0, 3)

#: Design domain of the hull, planar, and corner regions.
DESIGN_DOMAIN: Final[Box] = Box(np.full(2, -1.0), np.full(2, 2.0))

#: Domain of the designs and of the trimming-order regions.
UNIT_DOMAIN: Final[Box] = Box(np.zeros(2), np.ones(2))

#: Path of the 30 fixed designs, next to this module.
DESIGNS_FILE: Final[Path] = (
    Path(__file__).resolve().parent
    / "data"
    / "candidate_space_geometry"
    / "candidate_space_designs.csv"
)

#: Score levels of the score figures, from -0.5 to 2.5 in steps of 0.1.
SCORE_LEVELS: Final[FloatArray] = np.linspace(-0.5, 2.5, 31)


class CandidateSpaceGeometrySettings(TypedDict, total=False):
    """Name the settings of :func:`run` that a fast first run replaces.

    Each key is a keyword of :func:`run`, with the same meaning and type. A typed dictionary
    declares the value type of each key, so ``run(**settings)`` passes type-checked keywords.
    """

    grid_points: int


#: Reduced configuration of a fast first run: score grids of 201 by 201 points instead of
#: 1000 by 1000. The contours and boundaries are coarser; every printed number stays the same.
FAST_FIRST_RUN: Final[CandidateSpaceGeometrySettings] = {"grid_points": 201}


def load_candidate_space_designs() -> FloatArray:
    """Read the 30 fixed designs of the corner-removal and trimming-order parts.

    No inputs.

    Returns
    -------
    FloatArray
        Designs of shape ``(30, 2)`` in ``[0, 1]^2``, one design per row, read from
        ``data/candidate_space_geometry/candidate_space_designs.csv`` next to this module.

    Raises
    ------
    FileNotFoundError
        If the data file is missing.
    ValueError
        If the file does not hold 30 rows of two finite coordinates.
    """
    designs = np.loadtxt(DESIGNS_FILE, delimiter=",", skiprows=1, ndmin=2)
    if designs.shape != (30, 2) or not np.all(np.isfinite(designs)):
        raise ValueError(f"{DESIGNS_FILE.name} must hold 30 rows of two finite coordinates")
    return designs


def hull_expansion_vectors(
    region: ConvexHullRegion, growth_rate: float
) -> tuple[FloatArray, FloatArray]:
    """Return the vertex centroid and the growth displacement of every hull vertex.

    The function reproduces the expansion rule of :meth:`ConvexHullRegion.expanded` for
    drawing; ``expanded`` stays the authority. The vertex ``i`` moves to
    ``region.vertices[i] + displacement[i]`` before the refit.

    Parameters
    ----------
    region : ConvexHullRegion
        Fitted hull region; ``region.vertices`` holds its ``n_vertices`` vertices in ``d``
        coordinates.
    growth_rate : float
        Finite, nonnegative step in unit-domain coordinates.

    Returns
    -------
    centroid : FloatArray
        Vertex centroid of shape ``(d,)`` in design units: ``lb + c_u * w``.
    displacement : FloatArray
        Displacements of shape ``(n_vertices, d)`` in design units, one per row of
        ``region.vertices``: ``w * s_i * q_i``.

    Raises
    ------
    TypeError
        If ``growth_rate`` is not a real number.
    ValueError
        If ``growth_rate`` is negative or not finite, or the region is not fitted.

    Notes
    -----
    With the bounds ``[lb, ub]`` of the region and ``w = ub - lb``, the vertices have the
    unit-domain coordinates ``u = (vertices - lb) / w`` and the centroid ``c_u = mean(u)``. The
    direction ``q_i`` is ``unit(u_i - c_u)`` when ``region.normalize_growth_direction`` is
    true, else ``unit(vertices_i - (lb + c_u * w))`` (the default of
    :meth:`ConvexHullRegion.fit` is false). ``unit`` divides each row by its largest magnitude
    and then by its Euclidean norm; a zero row stays zero. The first division keeps tiny and
    huge rows from losing their direction and gives the rounding of the library. The step is
    ``s_i = min(growth_rate, t_i)``, where ``t_i`` is the distance along ``q_i`` from ``u_i``
    to the first face of ``[0, 1]^d``: ``(1 - u_ij) / q_ij`` for ``q_ij > 0``,
    ``-u_ij / q_ij`` for ``q_ij < 0``, and ``+inf`` for ``q_ij = 0``.
    """
    rate = _checked_real(growth_rate, "growth_rate")
    if rate < 0.0:
        raise ValueError(f"growth_rate must be nonnegative; received {rate!r}")
    if region.vertices is None:
        raise ValueError("region must be a fitted hull with vertices")
    lower, upper = region.bounds.lower, region.bounds.upper
    width = upper - lower
    unit_vertices = (region.vertices - lower) / width
    centroid_unit = np.mean(unit_vertices, axis=0)
    if region.normalize_growth_direction:
        raw = unit_vertices - centroid_unit
    else:
        raw = region.vertices - (lower + centroid_unit * width)
    largest = np.max(np.abs(raw), axis=1, keepdims=True)
    scaled = np.divide(raw, largest, out=np.zeros_like(raw), where=largest > 0.0)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    direction = np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        to_face = np.where(
            direction > 0.0,
            (1.0 - unit_vertices) / direction,
            np.where(direction < 0.0, -unit_vertices / direction, np.inf),
        )
    step = np.minimum(rate, np.min(to_face, axis=1))
    return lower + centroid_unit * width, width * step[:, None] * direction


def trim_hull_in_order(
    designs: FloatArray, is_good: BoolArray, order: Sequence[int], design_space: Box
) -> ConvexHullRegion:
    """Trim a fresh convex-hull region with the rejected designs in one order.

    Parameters
    ----------
    designs : FloatArray
        Designs of shape ``(n, d)``, one design per row.
    is_good : BoolArray
        Labels of shape ``(n,)``: true for good designs, false for rejected designs.
    order : Sequence[int]
        Distinct zero-based rows of rejected designs, in the order of trimming.
    design_space : Box
        Domain of the new region.

    Returns
    -------
    ConvexHullRegion
        The trimmed region of :func:`designoptpy.sso.trim_components` with
        ``TrimmingPasses.FULL`` and one component of all ``d`` variables.

    Raises
    ------
    ValueError
        If ``is_good`` does not have one entry per design, or ``order`` holds a row outside the
        designs, a repeated row, or the row of a good design.
    """
    labels = np.asarray(is_good, dtype=bool)
    if labels.shape != (designs.shape[0],):
        raise ValueError("is_good must have one entry per design")
    rows = np.asarray(order, dtype=np.int64)
    if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= designs.shape[0]):
        raise ValueError("order must hold zero-based rows of the designs")
    if np.unique(rows).size != rows.size:
        raise ValueError("order must not repeat a row")
    if np.any(labels[rows]):
        raise ValueError("order must hold only rows of rejected designs")
    dimension = designs.shape[1]
    layout = ComponentLayout((np.arange(dimension),), dimension)
    result = trim_components(
        designs,
        labels,
        rows,
        [ConvexHullRegion(design_space)],
        layout,
        passes=TrimmingPasses.FULL,
    )
    region = result.regions[0]
    assert isinstance(region, ConvexHullRegion)
    return region


@dataclass(frozen=True, slots=True, eq=False)
class CandidateSpaceGeometry(ImmutableArrayRecord):
    """Store the designs and the regions of the four parts of the study.

    Attributes
    ----------
    hull_designs : FloatArray
        Uniform random designs of shape ``(n_hull_designs, 2)`` in ``[0, 1]^2``.
    hull_inside : BoolArray
        Membership of each hull design in ``hull``, shape ``(n_hull_designs,)``.
    hull : ConvexHullRegion
        Hull of the first ``n_defining_designs`` designs on ``[-1, 2]^2``.
    hull_vertex_centroid : FloatArray
        Vertex centroid of ``hull``, shape ``(2,)``.
    hull_expansion : FloatArray
        Growth displacement of each hull vertex, shape ``(n_vertices, 2)``, one per row of
        ``hull.vertices``.
    expanded_hull : ConvexHullRegion
        ``hull.expanded(hull_growth_rate)``.
    planar : PlanarRegion
        Planar-trimming region trimmed by the hull designs outside the hull.
    corner_designs : FloatArray
        The 30 fixed designs, shape ``(30, 2)``.
    corner_good : BoolArray
        Labels of the fixed designs, shape ``(30,)``: false on :data:`CORNER_REJECTED_ROWS`.
    corner : CornerRemovalRegion
        Corner-removal region trimmed by the rejected fixed designs.
    grown_corner : CornerRemovalRegion
        ``corner.expanded(corner_growth_rate)``.
    corner_anchor_displacement : FloatArray or None
        Grown anchor minus anchor, shape ``(n_cuts, 2)``, for each pair of cuts at the same
        position. None when growth changed the cut list (a cut was dropped, or a direction at
        one position differs), because the cuts then have no pairing.
    order_good : BoolArray
        Labels of the fixed designs for the trimming-order part, shape ``(30,)``: false on
        :data:`ORDER_LISTED`.
    order_regions : tuple of ConvexHullRegion
        Hull regions on ``[0, 1]^2`` trimmed in the listed order and in the shuffled order.
    order_good_retained : tuple of int
        Good designs inside each region of ``order_regions``.
    """

    hull_designs: FloatArray
    hull_inside: BoolArray
    hull: ConvexHullRegion
    hull_vertex_centroid: FloatArray
    hull_expansion: FloatArray
    expanded_hull: ConvexHullRegion
    planar: PlanarRegion
    corner_designs: FloatArray
    corner_good: BoolArray
    corner: CornerRemovalRegion
    grown_corner: CornerRemovalRegion
    corner_anchor_displacement: FloatArray | None
    order_good: BoolArray
    order_regions: tuple[ConvexHullRegion, ConvexHullRegion]
    order_good_retained: tuple[int, int]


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


def _trimmed_region[R: CandidateRegion](
    designs: FloatArray, is_good: BoolArray, order: Sequence[int], region: R
) -> R:
    """Trim one fresh region of all variables with the rejected designs in one order.

    Parameters
    ----------
    designs : FloatArray
        Designs of shape ``(n, 2)``.
    is_good : BoolArray
        Labels of shape ``(n,)``.
    order : Sequence[int]
        Zero-based rows of the rejected designs, in the order of trimming.
    region : CandidateRegion
        Fresh region to trim.

    Returns
    -------
    CandidateRegion
        The trimmed region, of the type of ``region``.
    """
    layout = ComponentLayout((np.arange(2),), 2)
    trimmed = trim_components(designs, is_good, np.asarray(order), [region], layout).regions[0]
    assert isinstance(trimmed, type(region))
    return trimmed


def run(
    *,
    n_hull_designs: int = 20,
    n_defining_designs: int = 8,
    hull_growth_rate: float = 0.1,
    corner_growth_rate: float = 0.05,
    trimming_slack: float = 0.5,
    grid_points: int = 1000,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CandidateSpaceGeometry:
    """Fit, grow, and trim the regions of the four parts, print their geometry, and draw it.

    Parameters
    ----------
    n_hull_designs : int, default=20
        Number of uniform random designs of the hull part; an integer of at least 4.
    n_defining_designs : int, default=8
        Number of leading designs that define the hull; an integer in ``[3, n_hull_designs]``.
    hull_growth_rate : float, default=0.1
        Growth rate of the hull; finite and nonnegative.
    corner_growth_rate : float, default=0.05
        Growth rate of the corner-removal region; finite and nonnegative.
    trimming_slack : float, default=0.5
        Trimming slack of the planar and corner regions, in ``[0, 1]``.
    grid_points : int, default=1000
        Points per axis of each score grid over ``[-1, 2]^2``, and of the filled regions;
        an integer of at least 2.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the hull designs, converted once with ``numpy.random.default_rng``. An
        integer seed gives reproducible designs. A Generator is used directly and advances.
        None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/candidate_space_geometry/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, the eight figures,
        and ``Results.json`` with the settings and the printed values. None writes no file.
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
    CandidateSpaceGeometry
        Designs, labels, and regions of the four parts.

    Raises
    ------
    TypeError
        If an integer input is not an integer, a growth rate or ``trimming_slack`` is not a
        real number, ``show_figures`` or ``keep_figures`` is not a Boolean, or
        ``numpy.random.default_rng`` rejects the type of ``rng``.
    ValueError
        If an input lies outside its domain, or ``numpy.random.default_rng`` rejects the value
        of ``rng``; these checks run before the run folder is created. Also if the defining
        designs do not span the plane, which :meth:`ConvexHullRegion.fit` rejects during the
        run.

    Notes
    -----
    Corner growth pairs cut ``i`` of ``corner.cuts`` with cut ``i`` of ``grown_corner.cuts``
    when both lists have the same length and the same direction at every position. Otherwise
    growth dropped a cut (with the fixed data, for example at the rate 0.5), and the run prints
    ``corner growth changed the cut list (<n> of <m> cuts remain); anchor displacements are
    not drawn``. A valid growth rate never makes the run fail. The default run prints 10 of 20
    hull designs inside a hull of 6 vertices, 4 planar cuts, 5 corner cuts that remove the rows
    5, 6, 9, 11, 12, 17, 21, 22, 25, 27, 28, and 29, and 8 (listed) and 9 (shuffled) of 17 good
    designs kept. When a figure fails to draw or save, the call closes all of its figures
    before the error propagates.
    """
    n_hull_designs = validate_integer(n_hull_designs, "n_hull_designs", minimum=4)
    n_defining_designs = validate_integer(n_defining_designs, "n_defining_designs", minimum=3)
    if n_defining_designs > n_hull_designs:
        raise ValueError(
            "n_defining_designs must be at most n_hull_designs; "
            f"received {n_defining_designs} and {n_hull_designs}"
        )
    hull_rate = _checked_real(hull_growth_rate, "hull_growth_rate")
    corner_rate = _checked_real(corner_growth_rate, "corner_growth_rate")
    for name, rate in (("hull_growth_rate", hull_rate), ("corner_growth_rate", corner_rate)):
        if rate < 0.0:
            raise ValueError(f"{name} must be nonnegative; received {rate!r}")
    slack = _checked_real(trimming_slack, "trimming_slack")
    planar_options = PlanarTrimmingOptions(trimming_slack=slack)
    corner_options = CornerTrimmingOptions(trimming_slack=slack)
    grid_points = validate_integer(grid_points, "grid_points", minimum=2)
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
        else RunArchive("candidate_space_geometry", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Part 1: hull membership and growth.
        hull_designs = random_sample(UNIT_DOMAIN, n_hull_designs, rng=generator)
        hull = ConvexHullRegion.fit(
            DESIGN_DOMAIN,
            hull_designs[:n_defining_designs],
            np.ones(n_defining_designs, dtype=bool),
        )
        hull_inside = hull.classify(hull_designs).is_inside
        # No refit: the hull of the inside designs is the same hull, because every inside
        # design lies in it and the defining designs are inside.
        centroid, expansion = hull_expansion_vectors(hull, hull_rate)
        expanded_hull = hull.expanded(hull_rate)
        # Part 2: planar trimming by the designs outside the hull.
        planar = _trimmed_region(
            hull_designs,
            hull_inside,
            np.flatnonzero(~hull_inside).tolist(),
            PlanarRegion(DESIGN_DOMAIN, trimming_options=planar_options),
        )
        # Part 3: corner removal by the rejected fixed designs, and its growth.
        corner_designs = load_candidate_space_designs()
        corner_good = np.ones(corner_designs.shape[0], dtype=bool)
        corner_good[list(CORNER_REJECTED_ROWS)] = False
        corner = _trimmed_region(
            corner_designs,
            corner_good,
            CORNER_REJECTED_ROWS,
            CornerRemovalRegion(DESIGN_DOMAIN, trimming_options=corner_options),
        )
        grown_corner = corner.expanded(corner_rate)
        paired = len(corner.cuts) == len(grown_corner.cuts) and all(
            np.array_equal(before.corner_direction, after.corner_direction)
            for before, after in zip(corner.cuts, grown_corner.cuts, strict=True)
        )
        displacement = (
            np.array(
                [
                    after.anchor - before.anchor
                    for before, after in zip(corner.cuts, grown_corner.cuts, strict=True)
                ]
            ).reshape(-1, 2)
            if paired
            else None
        )
        # Part 4: the same rejected designs in two orders.
        order_good = np.ones(corner_designs.shape[0], dtype=bool)
        order_good[list(ORDER_LISTED)] = False
        order_regions = (
            trim_hull_in_order(corner_designs, order_good, ORDER_LISTED, UNIT_DOMAIN),
            trim_hull_in_order(corner_designs, order_good, ORDER_SHUFFLED, UNIT_DOMAIN),
        )
        retained = (
            int(np.count_nonzero(order_regions[0].classify(corner_designs).is_inside & order_good)),
            int(np.count_nonzero(order_regions[1].classify(corner_designs).is_inside & order_good)),
        )
        geometry = CandidateSpaceGeometry(
            hull_designs=hull_designs,
            hull_inside=hull_inside,
            hull=hull,
            hull_vertex_centroid=centroid,
            hull_expansion=expansion,
            expanded_hull=expanded_hull,
            planar=planar,
            corner_designs=corner_designs,
            corner_good=corner_good,
            corner=corner,
            grown_corner=grown_corner,
            corner_anchor_displacement=displacement,
            order_good=order_good,
            order_regions=order_regions,
            order_good_retained=retained,
        )
        records = _print_geometry(geometry)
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
                    drawn = _draw_figures(
                        geometry, n_defining_designs=n_defining_designs, grid_points=grid_points
                    )
                    # Record every figure before the first save, so a failed save closes all.
                    figures.extend(figure for _, figure in drawn)
                    if archive is not None:
                        assert archive.path is not None
                        for stem, figure in drawn:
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
                run_name="candidate_space_geometry",
                elapsed_seconds=elapsed,
                settings={
                    "n_hull_designs": n_hull_designs,
                    "n_defining_designs": n_defining_designs,
                    "hull_growth_rate": hull_rate,
                    "corner_growth_rate": corner_rate,
                    "trimming_slack": slack,
                    "grid_points": grid_points,
                    "seed": seed,
                },
                results=records,
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return geometry


def _signs(direction: BoolArray) -> str:
    """Return a corner direction as signs, for example ``(-, +)``.

    Parameters
    ----------
    direction : BoolArray
        Corner direction; true removes above the anchor.

    Returns
    -------
    str
        One ``+`` (above) or ``-`` (below) per coordinate, in parentheses.
    """
    return "(" + ", ".join("+" if entry else "-" for entry in direction) + ")"


def _point(values: FloatArray) -> str:
    """Return a point as text with five decimals, for example ``(0.31281, 0.24174)``.

    Parameters
    ----------
    values : FloatArray
        Finite vector.

    Returns
    -------
    str
        Parenthesized, comma-separated values.
    """
    return "(" + ", ".join(f"{float(value):.5f}" for value in values) + ")"


def _print_geometry(geometry: CandidateSpaceGeometry) -> dict[str, object]:
    """Print the geometry of the four parts and return the printed values.

    Parameters
    ----------
    geometry : CandidateSpaceGeometry
        Result of the run.

    Returns
    -------
    dict
        The ``results`` mapping of ``Results.json``: ``hull`` (``inside_count``,
        ``vertex_count``, ``vertex_centroid``, ``expansion_lengths``), ``planar``
        (``cut_count``, ``inside_count``), ``corner`` (``anchors``, ``corner_directions``,
        ``removed_rows``), ``corner_growth`` (``cut_count``, ``anchor_displacement`` or None),
        and ``trimming_order`` (``listed_retained``, ``shuffled_retained``, ``good_count``).
        Rows are zero-based.
    """
    hull = geometry.hull
    assert hull.vertices is not None
    inside_count = int(np.count_nonzero(geometry.hull_inside))
    lengths = np.linalg.norm(geometry.hull_expansion, axis=1)
    print(
        f"Hull: {inside_count} of {geometry.hull_designs.shape[0]} designs inside, "
        f"{hull.vertices.shape[0]} vertices, vertex centroid "
        f"{_point(geometry.hull_vertex_centroid)}",
        flush=True,
    )
    for vertex, length in zip(hull.vertices, lengths, strict=True):
        print(f"  vertex {_point(vertex)}: expansion length {length:.5f}", flush=True)
    planar_inside = int(np.count_nonzero(geometry.planar.classify(geometry.hull_designs).is_inside))
    print(
        f"Planar trimming: {len(geometry.planar.cuts)} cuts, "
        f"{planar_inside} of {geometry.hull_designs.shape[0]} designs inside",
        flush=True,
    )
    corner_inside = geometry.corner.classify(geometry.corner_designs).is_inside
    removed_rows = np.flatnonzero(~corner_inside)
    print(f"Corner removal: {len(geometry.corner.cuts)} cuts", flush=True)
    for index, cut in enumerate(geometry.corner.cuts):
        print(
            f"  cut {index + 1}: anchor {_point(cut.anchor)}, direction "
            f"{_signs(cut.corner_direction)} (+ removes above the anchor)",
            flush=True,
        )
    removed_good = np.flatnonzero(~corner_inside & geometry.corner_good)
    print(
        f"  removed rows {removed_rows.tolist()}; good designs removed by the cuts: "
        f"{removed_good.tolist()}",
        flush=True,
    )
    grown_cuts = geometry.grown_corner.cuts
    if geometry.corner_anchor_displacement is None:
        print(
            f"corner growth changed the cut list ({len(grown_cuts)} of "
            f"{len(geometry.corner.cuts)} cuts remain); anchor displacements are not drawn",
            flush=True,
        )
    else:
        print("Corner growth:", flush=True)
        for cut, moved in zip(
            geometry.corner.cuts, geometry.corner_anchor_displacement, strict=True
        ):
            print(
                f"  anchor {_point(cut.anchor)}: displacement {_point(moved)}",
                flush=True,
            )
    good_count = int(np.count_nonzero(geometry.order_good))
    for name, order, kept in zip(
        ("Listed", "Shuffled"),
        (ORDER_LISTED, ORDER_SHUFFLED),
        geometry.order_good_retained,
        strict=True,
    ):
        positions = ", ".join(f"{position + 1}: {row}" for position, row in enumerate(order))
        print(
            f"{name} order (position: row) {positions}; keeps {kept} of {good_count} good designs",
            flush=True,
        )
    return {
        "hull": {
            "inside_count": inside_count,
            "vertex_count": int(hull.vertices.shape[0]),
            "vertex_centroid": geometry.hull_vertex_centroid,
            "expansion_lengths": lengths,
        },
        "planar": {"cut_count": len(geometry.planar.cuts), "inside_count": planar_inside},
        "corner": {
            "anchors": [cut.anchor for cut in geometry.corner.cuts],
            "corner_directions": [cut.corner_direction for cut in geometry.corner.cuts],
            "removed_rows": removed_rows,
        },
        "corner_growth": {
            "cut_count": len(grown_cuts),
            "anchor_displacement": geometry.corner_anchor_displacement,
        },
        "trimming_order": {
            "listed_retained": geometry.order_good_retained[0],
            "shuffled_retained": geometry.order_good_retained[1],
            "good_count": good_count,
        },
    }


def _line_color(color: str) -> str | tuple[float, float, float]:
    """Return the line color of a role color: a darker shade of a light color.

    Parameters
    ----------
    color : str
        Matplotlib color of a role.

    Returns
    -------
    str or tuple of float
        ``color`` itself, or its shade at 0.75 brightness when the color is light, so that thin
        lines, outlines, and arrows stay visible on white.
    """
    from designoptpy.core.plotting.style import darker_color, is_light_color

    return darker_color(color, 0.75) if is_light_color(color) else color


def _hull_polygon(points: FloatArray) -> FloatArray:
    """Return the closed boundary polygon of the convex hull of two-dimensional points.

    Parameters
    ----------
    points : FloatArray
        Points of shape ``(n, 2)`` that span the plane.

    Returns
    -------
    FloatArray
        Hull vertices in counterclockwise order, shape ``(k + 1, 2)``; the last row repeats
        the first, so a line plot closes the polygon.
    """
    from scipy.spatial import ConvexHull

    ordered = points[ConvexHull(points).vertices]
    return np.vstack((ordered, ordered[:1]))


def _score_grid(region: CandidateRegion, grid_points: int) -> tuple[FloatArray, ...]:
    """Return the score of a region on a grid over the design domain.

    Parameters
    ----------
    region : CandidateRegion
        Region whose ``classify(...).score`` is evaluated.
    grid_points : int
        Points per axis, at least 2.

    Returns
    -------
    tuple of FloatArray
        ``(x1, x2, score)``: the grid coordinates of shape ``(grid_points, grid_points)`` and
        the scores of the same shape. The first axis runs along ``x2``.
    """
    grid, _ = compute_design_space_grid_value(
        lambda points: region.classify(points).score,
        DESIGN_DOMAIN,
        number_points=grid_points,
    )
    assert isinstance(grid, np.ndarray)
    return grid[..., 0], grid[..., 1], grid[..., 2]


def _arrow_handle(color: str | tuple[float, float, float]) -> Artist:
    """Return a legend handle that shows an arrow glyph.

    Parameters
    ----------
    color : str or tuple of float
        Arrow color.

    Returns
    -------
    Artist
        A ``Line2D`` without data whose marker is a right arrow. A legend draws a quiver as a
        filled box, so this handle replaces it.
    """
    from matplotlib.lines import Line2D

    return Line2D([], [], color=color, marker=r"$\rightarrow$", markersize=14, linestyle="none")


def _set_view(axes: Axes, points: FloatArray, margin: float) -> None:
    """Set equal axis scales, the view of a bounding box with a margin, and the axis labels.

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes.
    points : FloatArray
        Points of shape ``(n, 2)`` that the view must contain.
    margin : float
        Margin added on every side of the bounding box.

    Returns
    -------
    None
        No return value.
    """
    lower = points.min(axis=0) - margin
    upper = points.max(axis=0) + margin
    axes.set_xlim(lower[0], upper[0])
    axes.set_ylim(lower[1], upper[1])
    axes.set_aspect("equal")
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")


def _plot_designs(
    axes: Axes, designs: FloatArray, *, good: bool, label: str, clip: bool = True
) -> None:
    """Draw designs with the good marker (green open circle) or the bad marker (red cross).

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes.
    designs : FloatArray
        Designs of shape ``(n, 2)``.
    good : bool
        True draws the good marker, false the bad marker.
    label : str
        Legend label.
    clip : bool, default=True
        False keeps a marker whole at the axes edge.

    Returns
    -------
    None
        No return value.
    """
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR

    if good:
        style: dict[str, object] = {
            "marker": "o",
            "markersize": 7,
            "markerfacecolor": "none",
            "color": GOOD_COLOR,
        }
    else:
        style = {"marker": "x", "markersize": 8, "color": BAD_COLOR}
    axes.plot(
        designs[:, 0],
        designs[:, 1],
        linestyle="none",
        markeredgewidth=2.0,
        label=label,
        clip_on=clip,
        **style,  # type: ignore[arg-type]
    )


def _draw_figures(
    geometry: CandidateSpaceGeometry, *, n_defining_designs: int, grid_points: int
) -> list[tuple[str, Figure]]:
    """Draw the eight figures of the study and return them with their file stems.

    Parameters
    ----------
    geometry : CandidateSpaceGeometry
        Result of the run.
    n_defining_designs : int
        Number of designs that define the hull, for the legend.
    grid_points : int
        Points per axis of the score grids and of the region fills.

    Returns
    -------
    list of tuple of (str, Figure)
        File stem and pyplot figure, in the order of the module docstring.

    Notes
    -----
    The caller draws inside the figure style. When a step fails, the function closes the
    figures that it created before the error propagates.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import figure_size

    hull_vertices = geometry.hull.vertices
    assert hull_vertices is not None
    # The region fills use the grid spacing of the score grids.
    step_size = 1.0 / (grid_points - 1)
    drawn: list[tuple[str, Figure]] = []

    def new_axes(stem: str, size: tuple[float, float]) -> Axes:
        """Create a figure with one axes, record it under ``stem``, and return the axes.

        Parameters
        ----------
        stem : str
            File stem of the figure.
        size : tuple of float
            Figure width and height in inches.

        Returns
        -------
        Axes
            The axes of the new figure.
        """
        figure = plt.figure(figsize=size)
        drawn.append((stem, figure))
        return figure.subplots()

    try:
        corner_grid = _score_grid(geometry.corner, grid_points)
        _draw_hull_membership(
            new_axes("hull_membership", figure_size("square")), geometry, n_defining_designs
        )
        _draw_hull_growth(new_axes("hull_growth", figure_size("square")), geometry)
        _draw_score(
            new_axes("hull_score", figure_size("square")),
            _score_grid(geometry.hull, grid_points),
            boundary=_hull_polygon(hull_vertices),
        )
        _draw_score(
            new_axes("planar_score", figure_size("square")),
            _score_grid(geometry.planar, grid_points),
            boundary=None,
        )
        _draw_corner_removal(
            new_axes("corner_removal", figure_size("square")), geometry, corner_grid, step_size
        )
        _draw_corner_growth(
            new_axes("corner_growth", figure_size("square")),
            geometry,
            corner_grid,
            _score_grid(geometry.grown_corner, grid_points),
            step_size,
        )
        # The corner region is not convex, so its boundary is the zero level line.
        _draw_score(new_axes("corner_score", figure_size("square")), corner_grid, boundary=None)
        figure = plt.figure(figsize=figure_size("landscape"))
        drawn.append(("trimming_order", figure))
        _draw_trimming_order(figure, geometry, step_size)
    except BaseException:
        for _, created in drawn:
            plt.close(created)
        raise
    return drawn


def _draw_hull_membership(
    axes: Axes, geometry: CandidateSpaceGeometry, n_defining_designs: int
) -> None:
    """Draw the hull boundary and the designs inside and outside it.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    geometry : CandidateSpaceGeometry
        Result of the run.
    n_defining_designs : int
        Number of designs that define the hull, for the legend.

    Returns
    -------
    None
        No return value.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS

    assert geometry.hull.vertices is not None
    polygon = _hull_polygon(geometry.hull.vertices)
    axes.plot(
        polygon[:, 0],
        polygon[:, 1],
        color=_line_color(ITEM_COLORS[1]),
        linewidth=3.0,
        label=f"convex hull of the first {n_defining_designs} designs",
    )
    designs = geometry.hull_designs
    _plot_designs(axes, designs[geometry.hull_inside], good=True, label="designs inside the hull")
    _plot_designs(
        axes, designs[~geometry.hull_inside], good=False, label="designs outside the hull"
    )
    _set_view(axes, designs, 0.05)
    axes.figure.legend(loc="outside lower center", ncols=2, fontsize="small")


def _draw_hull_growth(axes: Axes, geometry: CandidateSpaceGeometry) -> None:
    """Draw the vertex centroid, the original and expanded hulls, and the expansion vectors.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    geometry : CandidateSpaceGeometry
        Result of the run.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The vectors start at the hull vertices and have their exact lengths in data units, so each
    vector ends at a vertex of the expanded hull.
    """
    from designoptpy.core.plotting.style import ITEM_COLORS

    hull_vertices = geometry.hull.vertices
    expanded_vertices = geometry.expanded_hull.vertices
    assert hull_vertices is not None and expanded_vertices is not None
    centroid = geometry.hull_vertex_centroid
    axes.plot(
        centroid[0],
        centroid[1],
        linestyle="none",
        marker="o",
        markersize=8,
        color=ITEM_COLORS[0],
        label="vertex centroid",
    )
    original = _hull_polygon(hull_vertices)
    axes.plot(
        original[:, 0],
        original[:, 1],
        linestyle="--",
        linewidth=2.0,
        color=_line_color(ITEM_COLORS[1]),
        label="original convex hull",
    )
    designs = geometry.hull_designs
    _plot_designs(axes, designs[geometry.hull_inside], good=True, label="designs inside the hull")
    vector_color = _line_color(ITEM_COLORS[2])
    axes.quiver(
        hull_vertices[:, 0],
        hull_vertices[:, 1],
        geometry.hull_expansion[:, 0],
        geometry.hull_expansion[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=vector_color,
    )
    expanded = _hull_polygon(expanded_vertices)
    axes.plot(
        expanded[:, 0],
        expanded[:, 1],
        linestyle="-",
        linewidth=3.0,
        color=_line_color(ITEM_COLORS[1]),
        label="expanded convex hull",
    )
    handles, labels = axes.get_legend_handles_labels()
    handles.insert(3, _arrow_handle(vector_color))
    labels.insert(3, "expansion vectors")
    _set_view(axes, expanded_vertices, 0.05)
    axes.figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize="small")


def _draw_score(axes: Axes, grid: tuple[FloatArray, ...], *, boundary: FloatArray | None) -> None:
    """Draw the score contours of one region and its boundary.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    grid : tuple of FloatArray
        ``(x1, x2, score)`` of :func:`_score_grid`.
    boundary : FloatArray or None
        Closed boundary polygon of shape ``(k, 2)``, or None to draw the zero level line of the
        score, which also follows a region that is not convex.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The score is signed (at most zero inside), so the contours take the signed colormap with
    limits symmetric about zero: blue below zero, grey at zero, and purple above. The boundary
    is dark grey, so it stays apart from the blue negative contours. Proportional spacing
    places each level line at its score on the colorbar.
    """
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    from designoptpy.core.plotting.style import NEUTRAL_COLOR, SIGNED_COLORMAP

    x1, x2, score = grid
    largest = float(np.max(np.abs(SCORE_LEVELS)))
    contours = axes.contour(
        x1,
        x2,
        score,
        levels=SCORE_LEVELS,
        cmap=SIGNED_COLORMAP,
        norm=Normalize(-largest, largest),
        linewidths=1.0,
    )
    axes.figure.colorbar(contours, ax=axes, label="region score", spacing="proportional")
    if boundary is not None:
        axes.plot(boundary[:, 0], boundary[:, 1], color=NEUTRAL_COLOR, linewidth=2.5)
    else:
        axes.contour(x1, x2, score, levels=[0.0], colors=[NEUTRAL_COLOR], linewidths=2.5)
    handles = [
        Line2D([], [], color=NEUTRAL_COLOR, linewidth=2.5),
        Line2D([], [], color=SIGNED_COLORMAP(0.5), linewidth=1.0),
    ]
    # The legend sits below the axes, because the contours fill the whole view.
    axes.figure.legend(
        handles,
        ["candidate region boundary", "score contours"],
        loc="outside lower center",
        ncols=2,
        fontsize="small",
    )
    _set_view(axes, np.array([[-1.0, -1.0], [2.0, 2.0]]), 0.0)


def _draw_corner_removal(
    axes: Axes, geometry: CandidateSpaceGeometry, grid: tuple[FloatArray, ...], step_size: float
) -> None:
    """Draw the trimmed corner region, the designs, the removed good designs, and the anchors.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    geometry : CandidateSpaceGeometry
        Result of the run.
    grid : tuple of FloatArray
        Score grid of the trimmed corner region, for its outline.
    step_size : float
        Grid step of the region fill, as a fraction of the plotted interval.

    Returns
    -------
    None
        No return value.
    """
    from matplotlib.patches import Patch

    from designoptpy.core.plotting.style import ITEM_COLORS, NEUTRAL_COLOR
    from designoptpy.sso.plotting import plot_region

    outline = _line_color(ITEM_COLORS[1])
    plot_region(axes, geometry.corner, step_size=step_size, colors=ITEM_COLORS[1], alpha=0.15)
    x1, x2, score = grid
    axes.contour(x1, x2, score, levels=[0.0], colors=[outline], linewidths=1.5)
    designs = geometry.corner_designs
    good = geometry.corner_good
    inside = geometry.corner.classify(designs).is_inside
    _plot_designs(axes, designs[good], good=True, label="good designs")
    _plot_designs(axes, designs[~good], good=False, label="rejected designs")
    removed_good = designs[good & ~inside]
    axes.plot(
        removed_good[:, 0],
        removed_good[:, 1],
        linestyle="none",
        marker="s",
        markersize=12,
        markerfacecolor="none",
        markeredgewidth=1.5,
        color=NEUTRAL_COLOR,
        label="good designs removed by the cuts",
    )
    anchors = np.array([cut.anchor for cut in geometry.corner.cuts]).reshape(-1, 2)
    axes.plot(
        anchors[:, 0],
        anchors[:, 1],
        linestyle="none",
        marker="*",
        markersize=10,
        color=ITEM_COLORS[3],
        label="cut anchors",
    )
    handles, labels = axes.get_legend_handles_labels()
    handles.insert(0, Patch(facecolor=ITEM_COLORS[1], alpha=0.15, edgecolor=outline, linewidth=1.5))
    labels.insert(0, "trimmed corner-removal region")
    _set_view(axes, np.array([[0.0, 0.0], [1.0, 1.0]]), 0.05)
    axes.figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize="small")


def _draw_corner_growth(
    axes: Axes,
    geometry: CandidateSpaceGeometry,
    trimmed_grid: tuple[FloatArray, ...],
    grown_grid: tuple[FloatArray, ...],
    step_size: float,
) -> None:
    """Draw the trimmed and grown corner regions, both anchor sets, and the grown evidence.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    geometry : CandidateSpaceGeometry
        Result of the run.
    trimmed_grid, grown_grid : tuple of FloatArray
        Score grids of the trimmed and the grown corner region, for their outlines.
    step_size : float
        Grid step of the region fill, as a fraction of the plotted interval.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The displacement vectors are drawn only when the cut lists pair
    (``corner_anchor_displacement`` is not None). The grown evidence points are constructed
    points of the grown region, not evaluated designs.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from designoptpy.core.plotting.style import ITEM_COLORS, NEUTRAL_COLOR
    from designoptpy.sso.plotting import plot_region

    outline = _line_color(ITEM_COLORS[1])
    x1, x2, score = trimmed_grid
    axes.contour(x1, x2, score, levels=[0.0], colors=[outline], linewidths=1.5, linestyles="--")
    plot_region(axes, geometry.grown_corner, step_size=step_size, colors=ITEM_COLORS[1], alpha=0.15)
    x1, x2, score = grown_grid
    axes.contour(x1, x2, score, levels=[0.0], colors=[outline], linewidths=1.5)
    anchors = np.array([cut.anchor for cut in geometry.corner.cuts]).reshape(-1, 2)
    grown_anchors = np.array([cut.anchor for cut in geometry.grown_corner.cuts]).reshape(-1, 2)
    # Inside evidence rows of each region; a region without a definition has none.
    trimmed_evidence, grown_evidence = (
        np.zeros((0, 2))
        if region.definition is None
        else region.definition.samples[region.definition.is_inside]
        for region in (geometry.corner, geometry.grown_corner)
    )
    # An empty anchor set, for example after growth dropped every cut, gets no legend entry.
    if anchors.shape[0]:
        axes.plot(
            anchors[:, 0],
            anchors[:, 1],
            linestyle="none",
            marker="o",
            markersize=9,
            markerfacecolor="none",
            markeredgewidth=1.5,
            color=ITEM_COLORS[3],
            label="anchors before growth",
        )
    if grown_anchors.shape[0]:
        axes.plot(
            grown_anchors[:, 0],
            grown_anchors[:, 1],
            linestyle="none",
            marker="*",
            markersize=10,
            color=ITEM_COLORS[3],
            label="anchors after growth",
        )
    handles, labels = axes.get_legend_handles_labels()
    if geometry.corner_anchor_displacement is not None and anchors.shape[0]:
        vector_color = _line_color(ITEM_COLORS[2])
        axes.quiver(
            anchors[:, 0],
            anchors[:, 1],
            geometry.corner_anchor_displacement[:, 0],
            geometry.corner_anchor_displacement[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=vector_color,
        )
        handles.append(_arrow_handle(vector_color))
        labels.append("anchor displacement")
    if grown_evidence.shape[0]:
        axes.plot(
            grown_evidence[:, 0],
            grown_evidence[:, 1],
            linestyle="none",
            marker=".",
            markersize=3,
            color=NEUTRAL_COLOR,
        )
        # A larger legend marker keeps the small dots visible in the legend.
        handles.append(
            Line2D([], [], linestyle="none", marker=".", markersize=6, color=NEUTRAL_COLOR)
        )
        labels.append("grown evidence points")
    handles[:0] = [
        Line2D([], [], color=outline, linewidth=1.5, linestyle="--"),
        Patch(facecolor=ITEM_COLORS[1], alpha=0.15, edgecolor=outline, linewidth=1.5),
    ]
    labels[:0] = ["trimmed region", "grown region"]
    # The view also holds the envelope of each region, so the grown fill is not cut off where
    # the envelope reaches beyond the evidence.
    envelopes = [
        np.vstack((region.plot_envelope.lower, region.plot_envelope.upper))
        for region in (geometry.corner, geometry.grown_corner)
    ]
    view = np.vstack((anchors, grown_anchors, trimmed_evidence, grown_evidence, *envelopes))
    _set_view(axes, view, 0.05)
    axes.figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize="small")


def _draw_trimming_order(
    figure: Figure, geometry: CandidateSpaceGeometry, step_size: float
) -> None:
    """Draw the regions of both trimming orders side by side.

    Parameters
    ----------
    figure : Figure
        Empty figure.
    geometry : CandidateSpaceGeometry
        Result of the run.
    step_size : float
        Grid step of the region fill, as a fraction of the plotted interval.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each rejected design carries its one-based position in the order of its panel, so the
    panels show which cut came first. Both regions exclude every rejected design but keep
    different good designs.
    """
    from matplotlib import patheffects
    from matplotlib.patches import Patch

    from designoptpy.core.plotting.style import ITEM_COLORS
    from designoptpy.sso.plotting import plot_region

    halo = [patheffects.withStroke(linewidth=2, foreground="white")]
    designs = geometry.corner_designs
    good = geometry.order_good
    good_count = int(np.count_nonzero(good))
    panels = figure.subplots(1, 2)
    for axes, name, order, region, kept in zip(
        panels,
        ("Listed", "Shuffled"),
        (ORDER_LISTED, ORDER_SHUFFLED),
        geometry.order_regions,
        geometry.order_good_retained,
        strict=True,
    ):
        plot_region(axes, region, step_size=step_size, colors=ITEM_COLORS[1], alpha=0.3)
        _plot_designs(axes, designs[good], good=True, label="good designs", clip=False)
        _plot_designs(axes, designs[~good], good=False, label="rejected designs", clip=False)
        for position, row in enumerate(order):
            axes.text(
                designs[row, 0] - 0.01,
                designs[row, 1] + 0.01,
                str(position + 1),
                fontsize=9,
                horizontalalignment="right",
                verticalalignment="bottom",
                path_effects=halo,
            )
        # Two title lines fit the width of one of two panels.
        axes.set_title(
            f"{name} order:\n{kept} of {good_count} good designs kept", fontsize="medium"
        )
        _set_view(axes, np.array([[0.0, 0.0], [1.0, 1.0]]), 0.0)
    handles, labels = panels[0].get_legend_handles_labels()
    handles.insert(0, Patch(facecolor=ITEM_COLORS[1], alpha=0.3))
    labels.insert(0, "trimmed convex-hull region")
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize="small")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Draw the geometry of hull, planar, and corner candidate regions, record the run "
            "below RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the reduced configuration of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    settings: CandidateSpaceGeometrySettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
