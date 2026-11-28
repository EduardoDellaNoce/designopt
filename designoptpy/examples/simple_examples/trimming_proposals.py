# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Show how a trimming proposal places a planar cut or a corner cut around one rejected sample.

Run from designoptpy with ``python examples/simple_examples/trimming_proposals.py``.

Problem. A candidate region must lose one rejected sample, the target. A trimming proposal is
a candidate cut that tries to remove the target. Each proposal reports its removal mask (the
rows that the cut removes) and its defining geometry. The proposal functions
:func:`~designoptpy.sso.planar_trimming_candidates` and
:func:`~designoptpy.sso.corner_removal_candidates` build these proposals. They classify points
only: they evaluate no requirement.

Fixture. The design domain is the unit box ``[0, 1]^d`` with ``d = 2`` or ``d = 3``. Five
fixed rows come first. Row 0 is the target. Rows 1 to 4 are preferred keep evidence: rows that
the cut should keep if it can. One hundred padding rows follow, a Latin hypercube sample of the
unit box from the seeded stream (seed 4). Padding rows have no label. They reveal the
geometry of each cut, but they never limit it, because every lesson sets
``consider_only_keep_in_slack=True``: only preferred keep rows limit how far a cut moves.

The two cut rules:

- A planar cut keeps the points ``x`` with ``(x - anchor) @ direction >= 0``, where
  ``direction = inward_normal / normalization``. The inward normal points to the retained
  side. ``normalization`` is the span of each coordinate over the preferred keep rows (a zero
  span uses one). Points on the plane stay inside.
- A corner cut removes a point only when every coordinate comparison holds: a true direction
  entry removes coordinates strictly above the anchor, a false entry strictly below it. This
  intersection is an open orthant (a corner region that extends from the anchor in one
  direction on every axis). Points on an anchor face stay inside.

The slack rule. Each anchor starts at the target and moves toward the retained side by
``1 - trimming_slack`` times the allowed gap. For a planar cut, the gap is the distance along
the normal, in normalized coordinates, to the nearest eligible keep row. With slack 0.5 the
anchor moves halfway: a horizontal unit normal, a target at ``x = 0.3``, and a nearest keep
row at ``x = 0.5`` give the anchor ``x = 0.4``. For a corner cut, the gap on each face is the
distance to the nearest allowed keep evidence whose limiting face is that coordinate, capped by
the sample bounds. The sample bounds include the padding rows, so the padding can cap a corner
shift. Slack 1 leaves the anchor at the target. A corner anchor on the target leaves the target
on the corner boundary, so the strict comparisons retain it.

Preferred keep evidence guides where a cut sits, but it does not guarantee survival: planar
proposal 2 of the default run removes three preferred keep rows.

The three lessons (``kind``):

- ``"planar"``: planar trimming in two coordinates, ``normalize_variables=True``,
  ``trimming_slack=0.5``; five proposals, one for each keep row and one for their centroid.
- ``"corner-2d"``: corner removal in two coordinates, ``normalize_variables=False``,
  ``trimming_slack=1.0``; four proposals, one for each corner orientation.
- ``"corner-3d"``: corner removal in three coordinates, ``normalize_variables=False``,
  ``trimming_slack=0.5``; eight proposals.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
one block for each lesson: the settings, then one line for each proposal with its geometry and
the rows that it removes. It records the console output and saves three Portable Network
Graphics (PNG) figures, ``planar_proposals.png``, ``corner_proposals_2d.png``, and
``corner_proposals_3d.png``, in a new ``RESULTS/trimming_proposals/<timestamp>`` folder below
the current folder. Each figure has one panel for each proposal. Then it shows the figures and
waits until their windows close. ``results_folder=None``, or the script option ``--no-save``,
writes no file. ``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and call :func:`proposal_lesson` without a figure:

>>> from examples.simple_examples.trimming_proposals import proposal_lesson
>>> lesson = proposal_lesson("planar", trimming_slack=0.0)  # doctest: +SKIP

Set ``trimming_slack=0.0`` and watch the anchors move to the keep evidence; set ``1.0`` and
watch them stay on the target. Change ``normalize_variables`` and compare the inward normals.
Compare the columns of ``lesson.removal``: column ``i`` is the removal mask of
``lesson.cuts[i]``. Draw a lesson with :func:`draw_proposals`, and set
``show_cut_geometry=False`` to see the classified points alone.
"""

from __future__ import annotations

import argparse
import logging
import math
import numbers
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, read_only_array
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import copy_generator, latin_hypercube_sample
from designoptpy.sso import (
    CornerCut,
    PlanarCut,
    corner_removal_candidates,
    planar_trimming_candidates,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

type ProposalKind = Literal["planar", "corner-2d", "corner-3d"]
"""Name of one proposal lesson: planar trimming, or corner removal in two or three coordinates."""

#: The three lessons, in the order of :func:`run`.
PROPOSAL_KINDS: Final[tuple[ProposalKind, ...]] = ("planar", "corner-2d", "corner-3d")

#: The five fixed rows of the two-coordinate lessons. Row 0 is the target.
FIXED_ROWS_2D: Final[FloatArray] = read_only_array(
    np.array([[0.31, 0.61], [0.47, 0.35], [0.18, 0.75], [0.66, 0.33], [0.62, 0.64]])
)

#: The five fixed rows of the three-coordinate lesson. Row 0 is the target.
FIXED_ROWS_3D: Final[FloatArray] = read_only_array(
    np.array(
        [
            [0.31, 0.61, 0.51],
            [0.47, 0.35, 0.45],
            [0.18, 0.75, 0.65],
            [0.66, 0.33, 0.33],
            [0.62, 0.64, 0.64],
        ]
    )
)

#: Number of unlabeled Latin hypercube padding rows after the fixed rows.
PADDING_ROWS: Final = 100

#: Zero-based row of the target, the rejected sample that each proposal tries to remove.
TARGET_ROW: Final = 0

#: Default ``(normalize_variables, trimming_slack)`` of each lesson.
_DEFAULT_SETTINGS: Final[dict[ProposalKind, tuple[bool, float]]] = {
    "planar": (True, 0.5),
    "corner-2d": (False, 1.0),
    "corner-3d": (False, 0.5),
}

#: Length of the drawn inside-direction arrow: 12 percent of the unit domain width.
_ARROW_LENGTH: Final = 0.12


@dataclass(frozen=True, slots=True, eq=False)
class ProposalLesson(ImmutableArrayRecord):
    """Store the fixture and the trimming proposals of one lesson.

    Attributes
    ----------
    kind : {"planar", "corner-2d", "corner-3d"}
        Lesson name: the proposal function and the dimension.
    samples : FloatArray
        Rows of shape ``(105, d)`` in ``[0, 1]^d``: the five fixed rows (rows 0 to 4), then the
        100 padding rows.
    target : int
        Zero-based row of the target, always 0.
    is_keep : BoolArray
        Preferred keep labels of shape ``(105,)``: true for rows 1 to 4 only.
    removal : BoolArray
        Removal masks of shape ``(105, n_proposals)``. Column ``i`` is true for each row that
        ``cuts[i]`` removes.
    cuts : tuple of PlanarCut, or tuple of CornerCut
        One cut for each proposal, in the order of the proposal function. The cuts stay
        borrowed library records.
    trimming_slack : float
        Executed slack in ``[0, 1]``.
    normalize_variables : bool
        Executed normalization switch.
    """

    kind: ProposalKind
    samples: FloatArray
    target: int
    is_keep: BoolArray
    removal: BoolArray
    cuts: tuple[PlanarCut, ...] | tuple[CornerCut, ...]
    trimming_slack: float
    normalize_variables: bool


def _checked_settings(
    kind: object, trimming_slack: object, normalize_variables: object
) -> tuple[ProposalKind, float, bool]:
    """Return the lesson kind and the executed settings after the input checks.

    Parameters
    ----------
    kind : object
        Candidate lesson name.
    trimming_slack : object
        Candidate slack override, or ``None`` for the default of the lesson.
    normalize_variables : object
        Candidate normalization override, or ``None`` for the default of the lesson.

    Returns
    -------
    tuple of (ProposalKind, float, bool)
        The lesson name, the executed slack in ``[0, 1]``, and the executed switch.

    Raises
    ------
    ValueError
        If ``kind`` names no lesson, or ``trimming_slack`` is not a finite real number in
        ``[0, 1]`` (a Boolean is not a number here).
    TypeError
        If ``normalize_variables`` is neither ``None`` nor a built-in ``bool``.

    Notes
    -----
    The messages equal those of the library proposal functions, which check the same values
    again. The lesson checks them first, before the padding draw, so a caller's generator does
    not advance on invalid input.
    """
    matched = [name for name in PROPOSAL_KINDS if name == kind]
    if not matched:
        raise ValueError("kind must be planar, corner-2d, or corner-3d")
    name = matched[0]
    default_normalize, default_slack = _DEFAULT_SETTINGS[name]
    if trimming_slack is None:
        slack = default_slack
    else:
        if isinstance(trimming_slack, bool) or not isinstance(trimming_slack, numbers.Real):
            raise ValueError("trimming_slack must lie in [0, 1]")
        slack = float(trimming_slack)
        if not math.isfinite(slack) or not 0.0 <= slack <= 1.0:
            raise ValueError("trimming_slack must lie in [0, 1]")
    if normalize_variables is None:
        normalize = default_normalize
    elif isinstance(normalize_variables, bool):
        normalize = normalize_variables
    else:
        raise TypeError("normalize_variables must be bool")
    return name, slack, normalize


def proposal_lesson(
    kind: ProposalKind,
    *,
    rng: np.random.Generator | int | None = 4,
    trimming_slack: float | None = None,
    normalize_variables: bool | None = None,
) -> ProposalLesson:
    """Build the fixture of one lesson and return every trimming proposal for its target.

    The function stacks the five fixed rows of the lesson's dimension and 100 Latin hypercube
    padding rows of the unit box. It then calls the proposal function of the lesson with
    target row 0 and preferred keep rows 1 to 4. The planar lesson calls
    :func:`~designoptpy.sso.planar_trimming_candidates` (reference designs ``"keep"``); the
    corner lessons call :func:`~designoptpy.sso.corner_removal_candidates` with
    ``corners_to_test="all"``. Both calls set ``consider_only_keep_in_slack=True``. The
    function draws no figure and writes no file.

    Parameters
    ----------
    kind : {"planar", "corner-2d", "corner-3d"}
        Lesson to build (see :data:`PROPOSAL_KINDS`).
    rng : numpy.random.Generator, int, or None, default=4
        Source of the padding stream, converted once with ``numpy.random.default_rng``. An
        integer seed gives a reproducible fixture. A Generator is used directly and advances.
        None draws fresh operating-system entropy.
    trimming_slack : float or None, default=None
        Slack in ``[0, 1]``. None uses the lesson default: 0.5 for ``"planar"`` and
        ``"corner-3d"``, 1.0 for ``"corner-2d"``.
    normalize_variables : bool or None, default=None
        Normalization switch of the proposal function. None uses the lesson default: true for
        ``"planar"``, false for the corner lessons.

    Returns
    -------
    ProposalLesson
        Fixture, removal masks, cuts, and executed settings. The planar lesson has 5
        proposals, ``"corner-2d"`` has 4, and ``"corner-3d"`` has 8.

    Raises
    ------
    ValueError
        If ``kind`` names no lesson, or ``trimming_slack`` is not a finite number in ``[0, 1]``.
    TypeError
        If ``normalize_variables`` is neither ``None`` nor a ``bool``.

    Notes
    -----
    The function checks every input before the padding draw, so a caller's generator does not
    advance on invalid input. Padding never limits a cut, because only preferred keep rows
    limit the displacement (``consider_only_keep_in_slack=True``). The corner sample bounds
    include the padding rows, so the padding can still cap a corner shift. The proposals
    classify points only; no requirement is evaluated.
    """
    name, slack, normalize = _checked_settings(kind, trimming_slack, normalize_variables)
    fixed = FIXED_ROWS_3D if name == "corner-3d" else FIXED_ROWS_2D
    dimension = fixed.shape[1]
    padding = latin_hypercube_sample(
        Box(np.zeros(dimension), np.ones(dimension)), PADDING_ROWS, rng=np.random.default_rng(rng)
    )
    samples = np.vstack((fixed, padding))
    is_keep = np.zeros(samples.shape[0], dtype=bool)
    is_keep[1 : fixed.shape[0]] = True
    cuts: tuple[PlanarCut, ...] | tuple[CornerCut, ...]
    if name == "planar":
        removal, cuts = planar_trimming_candidates(
            samples,
            TARGET_ROW,
            is_keep,
            trimming_slack=slack,
            consider_only_keep_in_slack=True,
            normalize_variables=normalize,
        )
    else:
        removal, cuts = corner_removal_candidates(
            samples,
            TARGET_ROW,
            is_keep,
            corners_to_test="all",
            trimming_slack=slack,
            consider_only_keep_in_slack=True,
            normalize_variables=normalize,
        )
    return ProposalLesson(name, samples, TARGET_ROW, is_keep, removal, cuts, slack, normalize)


def _vector_text(values: FloatArray) -> str:
    """Return a vector as plain text with three decimals, for example ``[0.474, -0.880]``.

    Parameters
    ----------
    values : FloatArray
        Finite vector of shape ``(d,)``.

    Returns
    -------
    str
        Bracketed, comma-separated values in ``{:.3f}`` format.
    """
    return "[" + ", ".join(f"{value:.3f}" for value in values) + "]"


def _corner_text(direction: BoolArray, *, math_text: bool) -> str:
    """Return the per-coordinate orientation of a corner, for example ``x1 above, x2 below``.

    Parameters
    ----------
    direction : BoolArray
        Corner direction of shape ``(d,)``. True removes above the anchor, false below it.
    math_text : bool
        True writes each variable as Matplotlib math text (``$x_{1}$``), for figure titles.
        False writes plain text (``x1``), for the console.

    Returns
    -------
    str
        One ``<variable> above`` or ``<variable> below`` item for each coordinate, in order.
    """
    names = [
        f"$x_{{{index + 1}}}$" if math_text else f"x{index + 1}" for index in range(len(direction))
    ]
    return ", ".join(
        f"{name} {'above' if entry else 'below'}"
        for name, entry in zip(names, direction, strict=True)
    )


def _print_lesson(lesson: ProposalLesson) -> None:
    """Print the settings of one lesson and one line for each of its proposals.

    Parameters
    ----------
    lesson : ProposalLesson
        Lesson of :func:`proposal_lesson`.

    Returns
    -------
    None
        No return value. The function prints to standard output with ``flush=True``.

    Notes
    -----
    A removal count counts every removed row: the target, the removed preferred keep rows,
    and the removed padding rows.
    """
    fixed_rows = int(np.count_nonzero(lesson.is_keep)) + 1
    dimension = lesson.samples.shape[1]
    title = (
        "Planar proposals"
        if lesson.kind == "planar"
        else f"Corner proposals in {dimension} coordinates"
    )
    print(
        f"{title} (normalize_variables={lesson.normalize_variables}, "
        f"trimming_slack={lesson.trimming_slack}): target row {lesson.target} at "
        f"{_vector_text(lesson.samples[lesson.target])}, "
        f"{int(np.count_nonzero(lesson.is_keep))} preferred keep rows, "
        f"{lesson.samples.shape[0] - fixed_rows} padding rows, {len(lesson.cuts)} proposals",
        flush=True,
    )
    cuts: tuple[PlanarCut | CornerCut, ...] = lesson.cuts
    for index, cut in enumerate(cuts):
        removed = lesson.removal[:, index]
        counts = (
            f"removes {int(np.count_nonzero(removed))} rows: "
            f"target {'yes' if removed[lesson.target] else 'no'}, "
            f"preferred keep rows {int(np.count_nonzero(removed & lesson.is_keep))}, "
            f"padding rows {int(np.count_nonzero(removed[fixed_rows:]))}"
        )
        if isinstance(cut, PlanarCut):
            print(
                f"  plane {index + 1}: inward normal {_vector_text(cut.inward_normal)}, "
                f"anchor {_vector_text(cut.anchor)}; {counts}",
                flush=True,
            )
        else:
            print(
                f"  corner {index + 1} ({_corner_text(cut.corner_direction, math_text=False)}): "
                f"anchor {_vector_text(cut.anchor)}; {counts}",
                flush=True,
            )


def _boundary_segment(cut: PlanarCut, lower: FloatArray, upper: FloatArray) -> FloatArray | None:
    """Return the part of a two-coordinate cut line that lies inside a box.

    Parameters
    ----------
    cut : PlanarCut
        Planar cut in two coordinates.
    lower, upper : FloatArray
        Finite ordered box bounds of shape ``(2,)``.

    Returns
    -------
    FloatArray or None
        Segment end points of shape ``(2, 2)``, one point per row, or None when the line
        misses the box.

    Notes
    -----
    The line is ``{x : (x - anchor) @ direction = 0}``. It runs along
    ``v = (-direction[1], direction[0])``, so ``x(t) = anchor + t v``. Each coordinate
    ``j`` with ``v[j] != 0`` stays inside its bounds for ``t`` between
    ``(lower[j] - anchor[j]) / v[j]`` and ``(upper[j] - anchor[j]) / v[j]``. A coordinate with
    ``v[j] == 0`` is constant: the whole line is inside its bounds or outside them. The segment
    runs between the ends of the intersection of these parameter intervals. This method is
    line clipping by parameter intervals (the Liang-Barsky method).
    """
    anchor = cut.anchor
    along = np.array([-cut.direction[1], cut.direction[0]])
    start, stop = -math.inf, math.inf
    for index in range(2):
        if along[index] == 0.0:
            if not lower[index] <= anchor[index] <= upper[index]:
                return None
            continue
        ends = sorted(
            (
                float((lower[index] - anchor[index]) / along[index]),
                float((upper[index] - anchor[index]) / along[index]),
            )
        )
        start, stop = max(start, ends[0]), min(stop, ends[1])
    if start > stop:
        return None
    return np.vstack((anchor + start * along, anchor + stop * along))


def _draw_cut_geometry(axes: Axes, cut: PlanarCut | CornerCut, dimension: int) -> None:
    """Draw the geometry of one cut in the unit domain: a plane line and arrow, or a corner.

    Parameters
    ----------
    axes : Axes
        Panel axes. Three-dimensional axes for ``dimension == 3``.
    cut : PlanarCut or CornerCut
        Cut to draw. A planar cut needs two coordinates.
    dimension : int
        Number of coordinates, 2 or 3.

    Returns
    -------
    None
        No return value. The artists carry the identifiers ``"trimming-boundary"``,
        ``"trimming-inside-direction"``, and ``"trimming-removed-region"``.

    Notes
    -----
    The planar arrow starts at the anchor and points along ``direction / |direction|``, to the
    retained side, with length 0.12. The corner is the removed orthant clipped to the domain:
    lower bound = domain lower bound with ``lower[j] = anchor[j]`` where the direction is true,
    upper bound = domain upper bound with ``upper[j] = anchor[j]`` where it is false.
    """
    from designoptpy.core.plotting.style import BAD_COLOR, NEUTRAL_COLOR
    from designoptpy.sso.box_plotting import plot_box

    lower, upper = np.zeros(dimension), np.ones(dimension)
    if isinstance(cut, PlanarCut):
        segment = _boundary_segment(cut, lower, upper)
        if segment is not None:
            # A line has z-order 2 and markers have 1. The same z-order as the markers keeps
            # the line below them, because artists of one z-order draw in the order added.
            axes.plot(
                segment[:, 0],
                segment[:, 1],
                color=NEUTRAL_COLOR,
                linewidth=1.5,
                zorder=1,
                gid="trimming-boundary",
                label="cut boundary",
            )
        arrow = _ARROW_LENGTH * cut.direction / np.linalg.norm(cut.direction)
        axes.quiver(
            cut.anchor[0],
            cut.anchor[1],
            arrow[0],
            arrow[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=NEUTRAL_COLOR,
            gid="trimming-inside-direction",
            label="inside direction",
        )
        return
    anchor = np.clip(cut.anchor, lower, upper)
    corner_lower = np.where(cut.corner_direction, anchor, lower)
    corner_upper = np.where(cut.corner_direction, upper, anchor)
    plot_box(
        axes,
        Box(corner_lower, corner_upper),
        color=BAD_COLOR,
        alpha=0.2 if dimension == 2 else 0.06,
        line_width=1.5 if dimension == 2 else 1.2,
        gid="trimming-removed-region",
        label="removed corner interior",
    )


def _draw_panel(axes: Axes, lesson: ProposalLesson, index: int, *, show_cut_geometry: bool) -> None:
    """Draw the classified rows and, on request, the geometry of one proposal.

    Parameters
    ----------
    axes : Axes
        Panel axes; three-dimensional axes for a three-coordinate lesson.
    lesson : ProposalLesson
        Lesson of :func:`proposal_lesson`.
    index : int
        Zero-based proposal index.
    show_cut_geometry : bool
        Draw the cut line and arrow, or the removed corner, first.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Later categories lie on top: cut geometry, retained rows, removed rows, preferred keep
    rows, the target, and the anchor. A preferred keep row or the target therefore shows its
    removal marker below its own marker. An empty category draws nothing and gets no legend
    entry.
    """
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, ITEM_COLORS, NEUTRAL_COLOR

    cut = lesson.cuts[index]
    removed = lesson.removal[:, index]
    dimension = lesson.samples.shape[1]
    if show_cut_geometry:
        _draw_cut_geometry(axes, cut, dimension)

    def scatter(rows: FloatArray, **style: object) -> None:
        """Draw ``rows`` with ``style`` on the panel, or nothing when ``rows`` is empty.

        Parameters
        ----------
        rows : FloatArray
            Points of shape ``(n, d)``.
        **style : object
            Matplotlib scatter properties.

        Returns
        -------
        None
            No return value.
        """
        if rows.shape[0]:
            axes.scatter(*rows.T, **style)  # type: ignore[arg-type]

    keep_rows = lesson.samples[lesson.is_keep]
    target_row = lesson.samples[[lesson.target]]
    scatter(
        lesson.samples[~removed],
        marker=".",
        color=ITEM_COLORS[0],
        label="retained by the proposal",
    )
    scatter(lesson.samples[removed], marker="x", color=BAD_COLOR, label="removed by the proposal")
    scatter(keep_rows, marker="*", color=GOOD_COLOR, s=80, label="preferred keep evidence")
    scatter(
        target_row,
        marker="o",
        facecolors="none",
        edgecolors=ITEM_COLORS[3],
        s=120,
        label="removal target",
    )
    scatter(
        cut.anchor[None, :],
        marker="+",
        color=NEUTRAL_COLOR,
        s=120,
        label="anchor",
    )
    # The titles use the base text size, so the longest title fits above its panel. Math text
    # draws the minus sign of a negative normal component; the font has no plain minus glyph.
    if isinstance(cut, PlanarCut):
        normal = cut.inward_normal
        axes.set_title(
            f"Plane {index + 1}: inward normal $[{normal[0]:.3f}, {normal[1]:.3f}]$",
            fontsize="medium",
        )
    else:
        axes.set_title(
            f"Corner {index + 1}: {_corner_text(cut.corner_direction, math_text=True)}",
            fontsize="medium",
        )
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    if dimension == 3:
        from mpl_toolkits.mplot3d.axes3d import Axes3D

        scene = cast(Axes3D, axes)
        scene.set_zlim(0.0, 1.0)
        scene.set_zlabel("$x_{3}$")
        scene.set_box_aspect((1.0, 1.0, 1.0))
        scene.view_init(elev=25, azim=35)
    else:
        axes.set_aspect("equal")


def draw_proposals(lesson: ProposalLesson, *, show_cut_geometry: bool = True) -> Figure:
    """Draw one panel for each proposal of a lesson and return the figure.

    Each panel shows the rows that the proposal retains (blue dots) and removes (red crosses),
    the preferred keep rows (green stars), the target (purple open circle), and the anchor
    (grey plus). With ``show_cut_geometry``, a planar panel also shows the cut line inside the
    domain and an arrow to the retained side, and a corner panel shows the removed corner
    interior (red fill). One legend above the panels names each category once.

    Parameters
    ----------
    lesson : ProposalLesson
        Lesson of :func:`proposal_lesson`.
    show_cut_geometry : bool, default=True
        Draw the cut line and inside-direction arrow (planar) or the removed corner (corner).

    Returns
    -------
    Figure
        Pyplot figure with a grid of panels: 2 x 3 for ``"planar"`` (the sixth panel is
        hidden), 2 x 2 for ``"corner-2d"``, and 2 x 4 three-dimensional panels for
        ``"corner-3d"``. Pyplot keeps the figure until ``matplotlib.pyplot.close(figure)``.

    Raises
    ------
    ValueError
        If the lesson has more proposals than its grid has panels, which a lesson of
        :func:`proposal_lesson` never has.

    Notes
    -----
    The function draws inside ``matplotlib.pyplot.rc_context(figure_style())``, the look of
    the library views. Every axis spans the unit domain ``[0, 1]``. Two-coordinate panels have
    equal axis scales, so the arrow looks perpendicular to its line. Three-coordinate panels
    have a cube box and the camera elevation 25 degrees and azimuth 35 degrees. A figure that
    fails to draw is closed before the error propagates.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.quiver import Quiver

    from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style

    # Rows, columns, and a size in inches that keeps the panels about square and the
    # four-column legend inside the figure.
    layout = {"planar": (2, 3, (11.5, 8.0)), "corner-2d": (2, 2, (8.8, 8.6))}
    rows, columns, size = layout.get(lesson.kind, (2, 4, (14.5, 8.8)))
    if len(lesson.cuts) > rows * columns:
        raise ValueError("the lesson has more proposals than the figure has panels")
    projection = "3d" if lesson.samples.shape[1] == 3 else None
    with plt.rc_context(figure_style()):
        figure = plt.figure(figsize=size)
        try:
            if projection == "3d":
                # The constrained layout leaves the axis names of three-dimensional axes out
                # of its space calculation (a Matplotlib design), and this camera puts the
                # x3 name left of each panel. A left strip of 0.4 inch keeps the x3 name of
                # the first column inside the figure.
                left = 0.4 / size[0]
                figure.set_layout_engine("constrained", rect=(left, 0.0, 1.0 - left, 1.0))
            panels = figure.subplots(
                rows, columns, squeeze=False, subplot_kw={"projection": projection}
            )
            handles: dict[str, Artist] = {}
            for index, axes in enumerate(panels.flat):
                if index >= len(lesson.cuts):
                    axes.set_visible(False)
                    continue
                _draw_panel(axes, lesson, index, show_cut_geometry=show_cut_geometry)
                for handle, label in zip(*axes.get_legend_handles_labels(), strict=True):
                    if isinstance(handle, Quiver):
                        # A legend draws a quiver as a filled box; an arrow glyph shows that
                        # the entry is a direction.
                        handle = Line2D(
                            [],
                            [],
                            color=NEUTRAL_COLOR,
                            marker=r"$\rightarrow$",
                            markersize=14,
                            linestyle="none",
                        )
                    handles.setdefault(label, handle)
            figure.legend(
                list(handles.values()), list(handles), loc="outside upper center", ncols=4
            )
        except BaseException:
            plt.close(figure)
            raise
    return figure


def run(
    *,
    show_cut_geometry: bool = True,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[ProposalLesson, ProposalLesson, ProposalLesson]:
    """Build the three proposal lessons, print their proposals, and draw one figure for each.

    The function calls :func:`proposal_lesson` for ``"planar"``, ``"corner-2d"``, and
    ``"corner-3d"``, each with the same initial padding stream, and prints one block for each
    lesson. It then draws one figure for each lesson with :func:`draw_proposals`.

    Parameters
    ----------
    show_cut_geometry : bool, default=True
        Draw the cut geometry in the figures (see :func:`draw_proposals`).
    rng : numpy.random.Generator, int, or None, default=4
        Source of the padding stream. It is converted once with ``numpy.random.default_rng``,
        and each lesson receives a copy of that generator, so the three lessons draw from the
        same initial state. A supplied Generator therefore does not advance. NumPy's global
        random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/trimming_proposals/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``planar_proposals.png``, ``corner_proposals_2d.png``, and
        ``corner_proposals_3d.png``. None writes no file.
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
    tuple of ProposalLesson
        The ``"planar"``, ``"corner-2d"``, and ``"corner-3d"`` lessons, in this order.

    Raises
    ------
    TypeError
        If ``show_cut_geometry`` is not a ``bool``, or ``rng`` has a type that
        ``numpy.random.default_rng`` rejects.
    ValueError
        If ``numpy.random.default_rng`` rejects the value of ``rng``, for example a negative
        seed.

    Notes
    -----
    Every input check runs before the run folder is created. The default run prints, for example (DesignOptPy, seed 4)::

        Planar proposals (normalize_variables=True, trimming_slack=0.5): target row 0 at [0.310, 0.610], 4 preferred keep rows, 100 padding rows, 5 proposals
          plane 1: inward normal [0.474, -0.880], anchor [0.338, 0.565]; removes 41 rows: target yes, preferred keep rows 1, padding rows 39

    The padding counts depend on the random stream. The figures are shown only after the run
    folder closes, because the open run folder copies the console output of the whole
    process. A figure that fails to draw or save is closed before the error propagates.
    """  # noqa: E501
    if not isinstance(show_cut_geometry, bool):
        raise TypeError("show_cut_geometry must be bool")
    # An invalid seed fails here, before the run folder exists.
    base = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trimming_proposals", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        lessons: list[ProposalLesson] = []
        for kind in PROPOSAL_KINDS:
            lesson = proposal_lesson(kind, rng=copy_generator(base))
            _print_lesson(lesson)
            lessons.append(lesson)
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also
            # with show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    for lesson, stem in zip(
                        lessons,
                        ("planar_proposals", "corner_proposals_2d", "corner_proposals_3d"),
                        strict=True,
                    ):
                        figure = draw_proposals(lesson, show_cut_geometry=show_cut_geometry)
                        figures.append(figure)
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(figure, archive.path / f"{stem}.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    planar, corner_2d, corner_3d = lessons
    return planar, corner_2d, corner_3d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Print the planar and corner trimming proposals of three lessons, record the run "
            "below RESULTS in the current folder, and show one figure for each lesson."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
