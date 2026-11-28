# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the facet-normal and the linear-programming membership tests of a convex hull.

Problem: decide whether four query points lie in the convex hull of five points, a 2-by-1
rectangle plus one interior point. The lesson classifies the same queries with two methods
and compares the labels. Then it tries both methods on three points of one line segment.

Assumptions: the points are fixed module constants. The hull is two-dimensional, so the
rectangle has area 2. The first two queries lie inside the rectangle and the last two
outside it. The three segment points span one direction only (their affine rank is 1).

A call of :func:`run`, and also direct execution, prints the hull area, one table row per
query with the label and the score of each method, whether the methods agree, the rank error
of the segment hull, and the segment labels of the linear-programming method. It records
this console output in a new ``RESULTS/convex_hull_membership/<timestamp>`` folder below the
current folder and saves one figure, ``convex_hull_membership.png``: the hull edges and the
queries that the facet method classifies. Then it shows the figure and waits until its
window closes. ``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. ``keep_figures=True`` keeps the
figure open after the call for interactive inspection.

Theory: a point is in the convex hull when nonnegative weights that sum to one reproduce
its coordinates. Such a weighted sum is a convex combination. The facet method computes the
hull boundary faces (facets) and their inward unit normals once. A query is inside when it
lies on the inner side of every facet plane, so each further query costs only dot products.
The method needs a hull that spans every coordinate direction (a full-dimensional hull). The
linear-programming (LP) method solves one feasibility linear program per query for the
convex-combination weights. It builds no facets, so it also classifies queries against a
lower-dimensional point set, such as a segment in the plane, but each query costs one solver
call. Both methods agree on full-dimensional hulls, up to their boundary tolerances.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import (
    compute_convex_hull,
    find_convex_hull_facet_normal_inside,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
)
from designoptpy.core.io import RunArchive

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

POINTS: Final[FloatArray] = np.array(
    [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [1.0, 0.5]], dtype=np.float64
)
"""Hull points: the corners of the rectangle ``[0, 2] x [0, 1]`` and its center."""

QUERY_POINTS: Final[FloatArray] = np.array(
    [[1.0, 0.5], [1.9, 0.9], [2.5, 0.5], [-0.1, 0.2]], dtype=np.float64
)
"""Queries: two inside the rectangle, then two outside it."""

SEGMENT_POINTS: Final[FloatArray] = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
"""Three points of one segment in the plane; their affine rank is 1."""

SEGMENT_QUERY_POINTS: Final[FloatArray] = np.array([[1.5, 1.5], [1.0, 0.0]], dtype=np.float64)
"""Segment queries: one on the segment, one beside it."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HullMembershipComparison(ImmutableArrayRecord):
    """Labels and scores of both membership methods for the rectangle and the segment.

    Attributes
    ----------
    points : numpy.ndarray of shape (5, 2)
        Hull points, :data:`POINTS`.
    query_points : numpy.ndarray of shape (4, 2)
        Queries, :data:`QUERY_POINTS`.
    facet_indices : numpy.ndarray of int64, shape (n_facets, 2)
        Rows of ``points`` that bound each hull edge, starting at zero.
    area : float
        Hull area; 2 for the rectangle.
    facet_inside : numpy.ndarray of bool, shape (4,)
        Labels of the facet method; true means inside.
    facet_score : numpy.ndarray of shape (4,)
        Largest facet deficit of each query, the signed distance outside the farthest
        violated facet plane. A nonpositive score means inside.
    linear_programming_inside : numpy.ndarray of bool, shape (4,)
        Labels of the LP method.
    linear_programming_score : numpy.ndarray of shape (4,)
        LP score: -1 for a feasible program (inside), 1 for a certified infeasible program
        (outside), NaN for an inconclusive solver result.
    segment_points : numpy.ndarray of shape (3, 2)
        Segment points, :data:`SEGMENT_POINTS`.
    segment_query_points : numpy.ndarray of shape (2, 2)
        Segment queries, :data:`SEGMENT_QUERY_POINTS`.
    segment_rank_error : str
        Message of the rank error that the segment hull raised; empty if no error was raised.
    segment_inside : numpy.ndarray of bool, shape (2,)
        LP labels of the segment queries.
    segment_score : numpy.ndarray of shape (2,)
        LP scores of the segment queries.
    """

    points: FloatArray
    query_points: FloatArray
    facet_indices: IntArray
    area: float
    facet_inside: BoolArray
    facet_score: FloatArray
    linear_programming_inside: BoolArray
    linear_programming_score: FloatArray
    segment_points: FloatArray
    segment_query_points: FloatArray
    segment_rank_error: str
    segment_inside: BoolArray
    segment_score: FloatArray


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> HullMembershipComparison:
    """Classify fixed queries with both hull membership methods, print, save, and show them.

    The function builds the rectangle hull with inward facet normals once and classifies the
    four queries against every facet half-space, with the automatic tolerance and no facet
    offset. It classifies the same queries with the LP method. Then it tries to build the hull
    of the three segment points, records the rank error, and classifies the segment queries
    with the LP method. It prints the results while it computes them.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/convex_hull_membership/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figure
        ``convex_hull_membership.png``. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    HullMembershipComparison
        Labels and scores of both methods, the hull area and edges, and the segment results.

    Raises
    ------
    TypeError
        If ``show_figures`` or ``keep_figures`` is not a Boolean. This check runs before the
        run folder is created.

    Notes
    -----
    The automatic facet tolerance shifts each facet score by a few units in the last place
    (about ``-2.2e-15`` and ``-4.4e-15`` here), so the scores are close to, but not exactly,
    ``[-0.5, -0.1, 0.5, 0.1]``. A figure that fails to draw or save is closed before the error
    propagates.
    """
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("convex_hull_membership", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Facet method: facets and inward normals once, then one dot product per facet.
        facet_points, inward_normals, facet_indices, area, _ = find_convex_hull_facet_normal_inside(
            POINTS
        )
        print(f"Hull area: {area:g} (the 2-by-1 rectangle)", flush=True)
        # No facet offset: the lesson shows the automatic tolerance alone.
        facet_inside, facet_score = is_in_convex_hull_with_facet_normal(
            facet_points, inward_normals, QUERY_POINTS
        )
        # LP method: one feasibility program per query for the convex-combination weights.
        linear_programming_inside, linear_programming_score = is_in_convex_hull_linear_programming(
            POINTS, QUERY_POINTS
        )
        print("query            facet label  facet score  LP label  LP score", flush=True)
        for index, query in enumerate(QUERY_POINTS):
            print(
                f"[{query[0]:5.2f}, {query[1]:5.2f}]   {_label(facet_inside[index]):>11}"
                f"  {facet_score[index]:11.3e}  {_label(linear_programming_inside[index]):>8}"
                f"  {linear_programming_score[index]:8g}",
                flush=True,
            )
        # The automatic tolerance moves each facet plane outward by a few units in the last
        # place, so the scores differ from the plain signed distances in the last digits.
        print(
            "Facet scores with all digits (the automatic tolerance shifts them slightly): "
            f"{facet_score.tolist()}",
            flush=True,
        )
        agree = bool(np.array_equal(facet_inside, linear_programming_inside))
        print(f"Both methods agree on every query: {agree}", flush=True)
        # The segment spans one direction, so its hull has no area and no facet normals.
        segment_rank_error = ""
        try:
            compute_convex_hull(SEGMENT_POINTS)
        except ValueError as error:
            segment_rank_error = str(error)
        print(f"Segment hull: {segment_rank_error or 'no error'}", flush=True)
        segment_inside, segment_score = is_in_convex_hull_linear_programming(
            SEGMENT_POINTS, SEGMENT_QUERY_POINTS
        )
        print(
            "Segment LP labels: "
            + ", ".join(
                f"[{query[0]:g}, {query[1]:g}] {_label(inside)}"
                for query, inside in zip(SEGMENT_QUERY_POINTS, segment_inside, strict=True)
            ),
            flush=True,
        )
        print(
            "The facet method needs a full-dimensional hull; the LP method does not, "
            "at the cost of one linear program per query.",
            flush=True,
        )
        comparison = HullMembershipComparison(
            points=POINTS,
            query_points=QUERY_POINTS,
            facet_indices=facet_indices,
            area=float(area),
            facet_inside=facet_inside,
            facet_score=facet_score,
            linear_programming_inside=linear_programming_inside,
            linear_programming_score=linear_programming_score,
            segment_points=SEGMENT_POINTS,
            segment_query_points=SEGMENT_QUERY_POINTS,
            segment_rank_error=segment_rank_error,
            segment_inside=segment_inside,
            segment_score=segment_score,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing the figure before the
            # show step. figure_style() gives the figure the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
                    _draw_membership(figure.subplots(), comparison)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "convex_hull_membership.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return comparison


def _draw_membership(axes: Axes, comparison: HullMembershipComparison) -> None:
    """Draw the hull edges and the queries classified by the facet method.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    comparison : HullMembershipComparison
        Result whose points, edges, queries, and facet labels are drawn.

    Returns
    -------
    None
        The function adds the artists, labels, legend, and title to ``axes``.

    Notes
    -----
    Green circles mark the queries inside and red crosses the queries outside, so the two
    classes stay apart also without color.
    """
    from designoptpy.core.plotting.geometry import plot_convex_hull_2d
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, item_color

    plot_convex_hull_2d(
        axes,
        comparison.points,
        comparison.facet_indices,
        colors=item_color(0),
        label="convex hull",
    )
    inside = comparison.query_points[comparison.facet_inside]
    outside = comparison.query_points[~comparison.facet_inside]
    axes.plot(
        inside[:, 0],
        inside[:, 1],
        linestyle="none",
        marker="o",
        color=GOOD_COLOR,
        label="inside (facet method)",
    )
    axes.plot(
        outside[:, 0],
        outside[:, 1],
        linestyle="none",
        marker="x",
        markersize=8,
        markeredgewidth=1.6,
        color=BAD_COLOR,
        label="outside (facet method)",
    )
    axes.set_aspect("equal")
    axes.grid(True)
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    # The legend sits below the axes, so it covers no edge or query.
    axes.figure.legend(loc="outside lower center", ncols=2)
    axes.set_title("Facet-normal membership of four queries")


def _label(inside: bool | np.bool_) -> str:
    """Return the printed name of a membership label.

    Parameters
    ----------
    inside : bool or numpy.bool_
        Membership label.

    Returns
    -------
    str
        ``"inside"`` for true and ``"outside"`` for false.
    """
    return "inside" if inside else "outside"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare two convex-hull membership tests, record the run below RESULTS in the "
            "current folder, and show the figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
