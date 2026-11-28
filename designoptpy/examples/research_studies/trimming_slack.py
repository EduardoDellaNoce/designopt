# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the cut boundaries of planar trimming and corner removal at several trimming slacks.

Run from designoptpy with ``python examples/research_studies/trimming_slack.py``.

Problem. A trimming cut removes a rejected design from a candidate region. The trimming slack
``s`` in ``[0, 1]`` sets how far the cut boundary moves from the rejected design toward the
nearest accepted designs: ``s = 1`` leaves the boundary at the rejected design, ``s = 0`` moves
it until it touches the nearest accepted design, and ``s = 0.5`` goes halfway. The study
computes the cut of one rejected design at ``(0.21, 0.32)`` among five accepted designs in the
unit square, for each slack and for both cut kinds, with the library proposal functions
:func:`designoptpy.sso.planar_trimming_candidates` and
:func:`designoptpy.sso.corner_removal_candidates`. It also counts the padding designs that each
boundary removes: unevaluated Latin hypercube designs that cover the domain, so their counts
estimate the removed area.

The slack rules:

- Planar cut. The normal points from the rejected design ``a`` toward the centroid of the
  accepted designs (``reference_designs="center"``), in coordinates normalized by the spans of
  the accepted designs. The gap ``g`` is the smallest distance along the normal from the
  rejected design to an eligible accepted design, in those normalized coordinates. The plane
  anchor moves from ``a`` along the normal by ``(1 - s) g``. The cut keeps the points ``x``
  with ``x . direction >= threshold``: the plane is inclusive, so a design on the plane stays.
- Corner cut. The cut removes the open corner toward the lower-left domain corner
  (``corners_to_test="away"`` chooses it). Each accepted design is limited by the coordinate of
  its largest normalized distance from ``a``. For each coordinate, the allowed move is the
  smallest distance among the designs limited by that coordinate, capped by the sample
  bounds. The anchor moves by ``(1 - s)`` times the allowed move in every coordinate. The
  corner is open: a design on a corner face stays.

At slack 1 the boundary passes through the rejected design. The inclusive plane and the open
corner keep it, so this cut alone does not remove it.

Tradeoff: a smaller slack removes more volume next to the rejected design, so the cut removes
the rejected design with more certainty and also removes unevaluated designs near it. It
leaves less margin to the accepted designs: at slack 0 the boundary touches the nearest one.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints,
for each slack, the planar cut anchor, whether the cut removes the rejected design, and the
padding designs that it removes; then the same for the corner cut. It records the console
output in a new ``RESULTS/trimming_slack/<timestamp>`` folder below the current folder and
saves the figures ``planar_slack.png`` (the planes) and ``corner_slack.png`` (the removed
corners), and ``Results.json``, the settings and the printed values. Then it shows the figures
and waits until their windows close. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and try other slacks without figures:

>>> from examples.research_studies.trimming_slack import run
>>> slacks = (1.0, 0.25)
>>> geometry = run(slack_values=slacks, results_folder=None, show_figures=False)  # doctest: +SKIP

Compare ``geometry.planar_cuts[k].anchor`` across the slacks. See also the example
``simple_examples/trimming_proposals.py``: it draws the trimming proposals of one target among
padding designs at one slack.
"""

from __future__ import annotations

import argparse
import math
import numbers
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    CornerCut,
    PlanarCut,
    corner_removal_candidates,
    planar_trimming_candidates,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: The rejected design.
REJECTED_DESIGN: Final[tuple[float, float]] = (0.21, 0.32)

#: The accepted designs.
ACCEPTED_DESIGNS: Final[tuple[tuple[float, float], ...]] = (
    (0.31, 0.61),
    (0.47, 0.35),
    (0.18, 0.75),
    (0.66, 0.33),
    (0.62, 0.64),
)

#: Default trimming slacks, from the boundary at the rejected design to the boundary at the
#: nearest accepted design.
SLACK_VALUES: Final[tuple[float, ...]] = (1.0, 0.5, 0.0)

#: Domain of the designs.
UNIT_DOMAIN: Final[Box] = Box(np.zeros(2), np.ones(2))


@dataclass(frozen=True, slots=True, eq=False)
class TrimmingSlackGeometry(ImmutableArrayRecord):
    """Store the planar and corner cuts of each slack and the padding counts.

    Attributes
    ----------
    slack_values : tuple of float
        Trimming slacks in ``[0, 1]``.
    planar_cuts : tuple of PlanarCut
        One planar cut per slack.
    corner_cuts : tuple of CornerCut
        One corner cut per slack.
    planar_removes_rejected : BoolArray
        Shape ``(n_slack,)``: whether each planar cut removes the rejected design.
    corner_removes_rejected : BoolArray
        Shape ``(n_slack,)``: whether each corner cut removes the rejected design.
    padding : FloatArray
        Padding designs of shape ``(n_padding, 2)``.
    planar_padding_removed : IntArray
        Shape ``(n_slack,)``: padding designs on the removed side of each plane,
        ``x . direction < threshold``.
    corner_padding_removed : IntArray
        Shape ``(n_slack,)``: padding designs strictly inside each removed corner.
    """

    slack_values: tuple[float, ...]
    planar_cuts: tuple[PlanarCut, ...]
    corner_cuts: tuple[CornerCut, ...]
    planar_removes_rejected: BoolArray
    corner_removes_rejected: BoolArray
    padding: FloatArray
    planar_padding_removed: IntArray
    corner_padding_removed: IntArray


def plane_segment_in_box(box: Box, anchor: ArrayLike, normal: ArrayLike) -> FloatArray:
    """Return the two points where a line in the plane meets the boundary of a box.

    Parameters
    ----------
    box : Box
        Two-dimensional box.
    anchor : array_like of shape (2,)
        Finite point on the line.
    normal : array_like of shape (2,)
        Finite, nonzero normal of the line ``{x : normal . (x - anchor) = 0}``. Only its
        direction matters: any positive multiple gives the same end points.

    Returns
    -------
    FloatArray
        Segment end points of shape ``(2, 2)``, one point per row.

    Raises
    ------
    ValueError
        If the box is not two-dimensional, ``anchor`` or ``normal`` is not a finite vector of
        shape ``(2,)``, ``normal`` is zero, or the line misses the box.

    Notes
    -----
    The line of the normal ``n`` runs along ``v = (-n2, n1)``, so ``x(t) = anchor + t v``.
    Each coordinate ``j`` with ``v_j != 0`` stays inside its bounds for ``t`` between
    ``(lower_j - anchor_j) / v_j`` and ``(upper_j - anchor_j) / v_j``; a coordinate with
    ``v_j = 0`` is constant. The segment runs between the ends of the intersection of these
    parameter intervals, a method called line clipping by parameter intervals.

    The function computes the parameter bounds and the end points in exact rational arithmetic
    (:class:`fractions.Fraction`). Each float is a ratio of two integers, so the quotients and
    products have no rounding, underflow, or overflow. Thus the clipping is exact, and each end
    point coordinate is rounded once, to the nearest float. The end points therefore lie in the
    box and depend only on the direction of the normal, also for a tiny or huge normal and for
    a box with sides of very different lengths. In floating-point arithmetic, a parameter bound
    of a tiny or huge normal can overflow or underflow, which gives wrong or NaN end points.
    """
    lower, upper = box.lower, box.upper
    if lower.size != 2:
        raise ValueError("plane_segment_in_box needs a two-dimensional box")
    point = np.asarray(anchor, dtype=np.float64)
    direction = np.asarray(normal, dtype=np.float64)
    for name, vector in (("anchor", point), ("normal", direction)):
        if vector.shape != (2,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be a finite vector of shape (2,)")
    if not np.any(direction != 0.0):
        raise ValueError("normal must not be zero")
    # Exact rationals: the clipping below carries no rounding error.
    exact_lower = [Fraction(value) for value in lower.tolist()]
    exact_upper = [Fraction(value) for value in upper.tolist()]
    exact_point = [Fraction(value) for value in point.tolist()]
    exact_normal = [Fraction(value) for value in direction.tolist()]
    along = [-exact_normal[1], exact_normal[0]]
    starts: list[Fraction] = []
    stops: list[Fraction] = []
    for index in range(2):
        if along[index] == 0:
            if not lower[index] <= point[index] <= upper[index]:
                raise ValueError("the line misses the box")
            continue
        ends = sorted(
            (
                (exact_lower[index] - exact_point[index]) / along[index],
                (exact_upper[index] - exact_point[index]) / along[index],
            )
        )
        starts.append(ends[0])
        stops.append(ends[1])
    # The normal is not zero, so at least one coordinate gave a parameter interval.
    start, stop = max(starts), min(stops)
    if start > stop:
        raise ValueError("the line misses the box")
    # float() rounds each exact end point coordinate once, to the nearest float.
    return np.array(
        [
            [float(origin + t * step) for origin, step in zip(exact_point, along, strict=True)]
            for t in (start, stop)
        ],
        dtype=np.float64,
    )


def removed_corner_box(box: Box, cut: CornerCut) -> Box:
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
    """
    lower, upper = box.lower, box.upper
    if cut.anchor.shape != lower.shape:
        raise ValueError("cut and box must have the same dimension")
    anchor = np.clip(cut.anchor, lower, upper)
    return Box(
        np.where(cut.corner_direction, anchor, lower),
        np.where(cut.corner_direction, upper, anchor),
    )


def _checked_slacks(slack_values: Sequence[float]) -> tuple[float, ...]:
    """Return the slack values after the input checks.

    Parameters
    ----------
    slack_values : Sequence[float]
        Candidate slacks.

    Returns
    -------
    tuple of float
        The slacks as floats.

    Raises
    ------
    TypeError
        If ``slack_values`` is not a sequence, or an entry is not a real number (a Boolean is
        not a number here).
    ValueError
        If ``slack_values`` is empty, or an entry is not finite or lies outside ``[0, 1]``.
    """
    if isinstance(slack_values, (str, bytes)) or not isinstance(slack_values, Sequence):
        raise TypeError(
            f"slack_values must be a sequence of real numbers; received "
            f"{type(slack_values).__name__}"
        )
    slacks: list[float] = []
    entries: Sequence[object] = slack_values
    for value in entries:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"slack_values entries must be real numbers; received {type(value).__name__}"
            )
        slack = float(value)
        if not math.isfinite(slack) or not 0.0 <= slack <= 1.0:
            raise ValueError(f"slack_values entries must lie in [0, 1]; received {slack!r}")
        slacks.append(slack)
    if not slacks:
        raise ValueError("slack_values must not be empty")
    return tuple(slacks)


def run(
    *,
    slack_values: Sequence[float] = SLACK_VALUES,
    n_padding: int = 100,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> TrimmingSlackGeometry:
    """Compute the planar and corner cut of each slack, count the removed padding, and draw them.

    Parameters
    ----------
    slack_values : Sequence[float], default=SLACK_VALUES
        Trimming slacks; a nonempty sequence of real numbers in ``[0, 1]``.
    n_padding : int, default=100
        Number of Latin hypercube padding designs in the unit square; an integer of at least 0.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the padding designs, converted once with ``numpy.random.default_rng``. An
        integer seed gives reproducible designs. A Generator is used directly and advances.
        None draws fresh operating-system entropy. With ``n_padding=0`` nothing is drawn.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/trimming_slack/<timestamp>`` run folder. A relative
        path starts at the current folder. The run folder receives ``Console Output.txt``, a
        copy of the console output of the call, the figures ``planar_slack.png`` and
        ``corner_slack.png``, and ``Results.json`` with the settings and the printed values of
        each slack. None writes no file.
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
    TrimmingSlackGeometry
        The cuts, the removal flags of the rejected design, the padding, and the counts.

    Raises
    ------
    TypeError
        If ``slack_values`` is not a sequence of real numbers, ``n_padding`` is not an
        integer, ``show_figures`` or ``keep_figures`` is not a Boolean, or
        ``numpy.random.default_rng`` rejects the type of ``rng``.
    ValueError
        If ``slack_values`` is empty or holds a value outside ``[0, 1]``, ``n_padding`` is
        negative, or ``numpy.random.default_rng`` rejects the value of ``rng``. These checks
        run before the run folder is created.
    RuntimeError
        If a proposal function returns another number of cuts than one.

    Notes
    -----
    The padding counts use the exact cut tests: ``x . direction < threshold`` for a plane and
    the strict corner inequalities for a corner. They omit the rounding allowance of region
    membership, which changes no count of random padding in practice. The planar normal and
    the corner direction do not depend on the slack. With the defaults, the planes anchor at
    ``(0.21, 0.32)``, ``(0.28119, 0.38461)``, and ``(0.35238, 0.44922)``, and the corners at
    ``(0.21, 0.32)``, ``(0.34, 0.465)``, and ``(0.47, 0.61)``; only the slacks below 1 remove
    the rejected design. A figure that fails to draw or save is closed before the error
    propagates.
    """
    slacks = _checked_slacks(slack_values)
    n_padding = validate_integer(n_padding, "n_padding", minimum=0)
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
        else RunArchive("trimming_slack", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        samples = np.vstack((np.array([REJECTED_DESIGN]), np.array(ACCEPTED_DESIGNS)))
        keep = np.ones(samples.shape[0], dtype=bool)
        keep[0] = False
        padding = (
            latin_hypercube_sample(UNIT_DOMAIN, n_padding, rng=generator)
            if n_padding
            else np.zeros((0, 2))
        )
        planar_cuts: list[PlanarCut] = []
        corner_cuts: list[CornerCut] = []
        planar_removes: list[bool] = []
        corner_removes: list[bool] = []
        for slack in slacks:
            planar_mask, planar = planar_trimming_candidates(
                samples, 0, keep, reference_designs="center", trimming_slack=slack
            )
            corner_mask, corner = corner_removal_candidates(
                samples, 0, keep, corners_to_test="away", trimming_slack=slack
            )
            if len(planar) != 1 or len(corner) != 1:
                raise RuntimeError(
                    f"expected one planar and one corner cut at slack {slack!r}; received "
                    f"{len(planar)} and {len(corner)}"
                )
            planar_cuts.append(planar[0])
            corner_cuts.append(corner[0])
            planar_removes.append(bool(planar_mask[0, 0]))
            corner_removes.append(bool(corner_mask[0, 0]))
        planar_counts = np.array(
            [int(np.count_nonzero(padding @ cut.direction < cut.threshold)) for cut in planar_cuts],
            dtype=np.int64,
        )
        corner_counts = np.array(
            [int(np.count_nonzero(_strictly_inside(padding, cut))) for cut in corner_cuts],
            dtype=np.int64,
        )
        geometry = TrimmingSlackGeometry(
            slack_values=slacks,
            planar_cuts=tuple(planar_cuts),
            corner_cuts=tuple(corner_cuts),
            planar_removes_rejected=np.array(planar_removes),
            corner_removes_rejected=np.array(corner_removes),
            padding=padding,
            planar_padding_removed=planar_counts,
            corner_padding_removed=corner_counts,
        )
        records = _print_geometry(geometry)
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing the figures before the
            # show step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for stem, planar_view in (("planar_slack", True), ("corner_slack", False)):
                        # A wide figure leaves room for the square axes and the legend at
                        # their right.
                        figure = plt.figure(figsize=figure_size("landscape"))
                        figures.append(figure)
                        _draw_slack(figure.subplots(), geometry, planar=planar_view)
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
                run_name="trimming_slack",
                elapsed_seconds=elapsed,
                settings={"slack_values": list(slacks), "n_padding": n_padding, "seed": seed},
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


def _strictly_inside(points: FloatArray, cut: CornerCut) -> BoolArray:
    """Return which points lie strictly inside the open corner of a cut.

    Parameters
    ----------
    points : FloatArray
        Points of shape ``(n, 2)``.
    cut : CornerCut
        Corner cut.

    Returns
    -------
    BoolArray
        Shape ``(n,)``: true where every directed coordinate inequality of the cut holds
        strictly, the rows that the cut removes.
    """
    above = points > cut.anchor
    below = points < cut.anchor
    return np.all(np.where(cut.corner_direction, above, below), axis=1)


def _print_geometry(geometry: TrimmingSlackGeometry) -> dict[str, object]:
    """Print the cuts of each slack and return the printed values.

    Parameters
    ----------
    geometry : TrimmingSlackGeometry
        Result of the run.

    Returns
    -------
    dict
        The ``results`` mapping of ``Results.json``: ``planar`` and ``corner``, each a list
        with one entry per slack: ``slack``, ``anchor``, ``removes_rejected``, and
        ``padding_removed``.
    """
    records: dict[str, object] = {}
    for kind, anchors, removes, counts in (
        (
            "planar",
            [cut.anchor for cut in geometry.planar_cuts],
            geometry.planar_removes_rejected,
            geometry.planar_padding_removed,
        ),
        (
            "corner",
            [cut.anchor for cut in geometry.corner_cuts],
            geometry.corner_removes_rejected,
            geometry.corner_padding_removed,
        ),
    ):
        entries: list[dict[str, object]] = []
        print(f"{kind.capitalize()} cuts:", flush=True)
        for slack, anchor, removed, count in zip(
            geometry.slack_values, anchors, removes, counts, strict=True
        ):
            print(
                f"  slack {slack:g}: anchor ({anchor[0]:.5f}, {anchor[1]:.5f}), "
                f"removes the rejected design: {'yes' if removed else 'no'}, "
                f"padding designs removed: {int(count)} of {geometry.padding.shape[0]}",
                flush=True,
            )
            entries.append(
                {
                    "slack": slack,
                    "anchor": anchor,
                    "removes_rejected": bool(removed),
                    "padding_removed": int(count),
                }
            )
        records[kind] = entries
    print(
        "At slack 1 the boundary passes through the rejected design. The inclusive plane and "
        "the open corner keep it, so this cut alone does not remove it.",
        flush=True,
    )
    return records


def _series_style(index: int, count: int) -> tuple[str, str]:
    """Return the item color and the item line style of slack ``index`` of ``count``.

    Parameters
    ----------
    index : int
        Zero-based position of the slack.
    count : int
        Number of slacks.

    Returns
    -------
    tuple of str
        The role color and its line style. Three slacks take the item colors 0, 3, and 2
        (blue, purple, yellow); other counts cycle through the item colors in order. The line
        style belongs to the item color, so the series stay apart in grayscale print.
    """
    from designoptpy.core.plotting.style import ITEM_LINESTYLES, item_color

    item = (0, 3, 2)[index] if count == 3 else index % len(ITEM_LINESTYLES)
    linestyle = ITEM_LINESTYLES[item]
    assert isinstance(linestyle, str)
    return item_color(item), linestyle


def _draw_slack(axes: Axes, geometry: TrimmingSlackGeometry, *, planar: bool) -> None:
    """Draw the boundaries of one cut kind at every slack, with the designs.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    geometry : TrimmingSlackGeometry
        Result of the run.
    planar : bool
        True draws the planes and the normal arrow; false draws the removed-corner outlines.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The plane segments span the unit square. The corner outlines are the closed boxes of the
    removed open corners, without fill. A light item color draws its line in a darker shade.
    The padding designs are faint background dots.
    """
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D

    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        NEUTRAL_COLOR,
        PHASE_COLOR,
        darker_color,
        is_light_color,
    )
    from designoptpy.sso.box_plotting import plot_box

    count = len(geometry.slack_values)
    for index, slack in enumerate(geometry.slack_values):
        color, linestyle = _series_style(index, count)
        line = to_hex(darker_color(color, 0.75)) if is_light_color(color) else color
        if planar:
            cut = geometry.planar_cuts[index]
            segment = plane_segment_in_box(UNIT_DOMAIN, cut.anchor, cut.direction)
            axes.plot(
                segment[:, 0],
                segment[:, 1],
                color=line,
                linestyle=linestyle,
                linewidth=2.0,
                label=f"plane at slack $s = {slack:g}$",
            )
        else:
            plot_box(
                axes,
                removed_corner_box(UNIT_DOMAIN, geometry.corner_cuts[index]),
                color=line,
                alpha=0.0,
                line_width=2.0,
                linestyle=linestyle,
                label=f"corner removed at slack $s = {slack:g}$",
            )
    padding = geometry.padding
    if padding.shape[0]:
        axes.plot(
            padding[:, 0],
            padding[:, 1],
            linestyle="none",
            marker=".",
            markersize=3,
            color=PHASE_COLOR,
            label="padding designs",
        )
    rejected = np.array(REJECTED_DESIGN)
    accepted = np.array(ACCEPTED_DESIGNS)
    axes.plot(
        rejected[0],
        rejected[1],
        linestyle="none",
        marker="x",
        markersize=9,
        markeredgewidth=2.0,
        color=BAD_COLOR,
        label="rejected design",
    )
    axes.plot(
        accepted[:, 0],
        accepted[:, 1],
        linestyle="none",
        marker="o",
        markersize=8,
        markerfacecolor="none",
        markeredgewidth=2.0,
        color=GOOD_COLOR,
        label="accepted designs",
    )
    handles, labels = axes.get_legend_handles_labels()
    if planar:
        direction = geometry.planar_cuts[0].direction
        arrow = 0.05 * direction / np.linalg.norm(direction)
        axes.quiver(
            rejected[0],
            rejected[1],
            arrow[0],
            arrow[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=NEUTRAL_COLOR,
            width=0.006,
        )
        # A legend draws a quiver as a box; an arrow glyph shows that the entry is a direction.
        handles.append(
            Line2D(
                [],
                [],
                color=NEUTRAL_COLOR,
                marker=r"$\rightarrow$",
                markersize=14,
                linestyle="none",
            )
        )
        labels.append("plane normal (toward the kept side)")
    limit = 0.7 if planar else 0.8
    axes.set_xlim(0.1, limit)
    axes.set_ylim(0.1, limit)
    axes.set_aspect("equal")
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    axes.figure.legend(handles, labels, loc="outside right center", fontsize="small")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare planar and corner cut boundaries at several trimming slacks, record the "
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
