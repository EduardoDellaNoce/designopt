# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Map two performance measures to deficits, good/bad labels, and scores on a grid.

Problem: a design has two performance measures, and each measure must lie between 2 and 3.
The lesson evaluates a grid of measure pairs, converts each measure to a deficit, labels each
pair good or bad, ranks the pairs with a score, and draws the score contours.

Assumptions: both measures run over ``numpy.linspace(1, 4, grid_size)``. Row ``r`` (starting
at zero) of the grid is ``[c[r // n], c[r % n]]`` with ``n = grid_size``: the first measure is
constant over ``n`` consecutive rows, and the second measure varies fastest. The deficit of a
measure ``m`` with the limits ``[2, 3]`` is ``max(2 - m, m - 3)`` divided by the automatic
normalization factor, the limit span 1.

A call of :func:`run`, and also direct execution, prints the grid shape, the normalization
factors, the count of good rows, the score range, and two worked examples. With the default
grid, 49 of 441 rows are good (the 7-by-7 coordinates 2.05, 2.2, ..., 2.95), and the scores
range over ``[-0.5, sqrt(2)]``. With ``"worst-case"`` scoring for both good and bad rows, the
range is ``[-0.5, 1.0]``. The run records this
console output in a new ``RESULTS/performance_score_contour/<timestamp>`` folder below the
current folder and saves one figure, ``score_contour.png``: the score contours over the
grid. Then it shows the figure and waits until its window closes. ``results_folder=None``,
or the script option ``--no-save``, writes no file. ``show_figures=False``, or
``--no-show``, shows no window. ``keep_figures=True`` keeps the figure open after the call
for interactive inspection.

Theory: a deficit at or below zero satisfies its requirement. A good design meets all
performance requirements, so a row is good when both deficits are at most zero; the label
uses only these inequalities. The score only ranks rows. With the default scoring policy, a
good row scores the negative geometric mean of its margin magnitudes, and a bad row scores
the Euclidean norm of its positive deficits. The measures ``[2.5, 2.5]`` give the deficits
``[-0.5, -0.5]``, a good label, and the score ``-0.5``. The measures ``[4, 4]`` give the
deficits ``[1, 1]``, a bad label, and the score ``sqrt(2)``. A score is not a general
distance to the satisfying square. Other scoring policies use other rankings and can change
every score, but no label. A coarse grid can miss a small satisfying region, so the contour
plot does not replace the requirement inequalities.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.evaluation import (
    DeficitScoringPolicy,
    deficit_to_label_score,
    measure_to_deficit,
)
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

LOWER_LIMIT: Final = (2.0, 2.0)
"""Lower limit of each measure."""

UPPER_LIMIT: Final = (3.0, 3.0)
"""Upper limit of each measure."""

CONTOUR_LEVELS: Final = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
"""Score levels of the contour figure; the zero level is included."""

LABELED_LEVELS: Final = (-0.4, -0.2, 0.0, 0.5, 1.0)
"""Levels of :data:`CONTOUR_LEVELS` that carry a value on their line; the colorbar names all."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ScoreGrid(ImmutableArrayRecord):
    """Measures, deficits, labels, and scores of the measure grid.

    Attributes
    ----------
    measures : numpy.ndarray of shape (n * n, 2)
        Grid rows ``[c[r // n], c[r % n]]``; the second measure varies fastest.
    deficits : numpy.ndarray of shape (n * n, 2)
        Normalized deficit of each measure; at most zero satisfies the requirement.
    labels : numpy.ndarray of bool, shape (n * n,)
        True for good rows, where both deficits are at most zero.
    scores : numpy.ndarray of shape (n * n,)
        Ranking score of each row under ``scoring_policy``.
    grid_shape : tuple of int
        ``(n, n)``.
    scoring_policy : DeficitScoringPolicy
        Policy that ranked the rows.
    """

    measures: FloatArray
    deficits: FloatArray
    labels: BoolArray
    scores: FloatArray
    grid_shape: tuple[int, int]
    scoring_policy: DeficitScoringPolicy


def run(
    *,
    grid_size: int = 21,
    scoring_policy: DeficitScoringPolicy | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ScoreGrid:
    """Evaluate the measure grid, print the summary and two worked examples, and draw it.

    A figure that fails to draw or save is closed before the error propagates.

    Parameters
    ----------
    grid_size : int, default=21
        Number of values of each measure; an integer of at least 2, because a contour needs a
        2-by-2 grid.
    scoring_policy : DeficitScoringPolicy or None, default=None
        Scoring rules for good and bad rows, with weights and options. None uses
        ``DeficitScoringPolicy()``: ``"geometric-mean"`` for good rows and
        ``"euclidean-norm"`` for bad rows. The policy changes the scores, not the labels.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/performance_score_contour/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figure
        ``score_contour.png``. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        false, the call draws no figure.

    Returns
    -------
    ScoreGrid
        Measures, deficits, labels, scores, the grid shape, and the policy.

    Raises
    ------
    TypeError
        If ``grid_size`` is not an integer, ``scoring_policy`` is neither a
        DeficitScoringPolicy nor None, or ``show_figures`` or ``keep_figures`` is not a
        Boolean.
    ValueError
        If ``grid_size`` is below 2. These checks run before the run folder is created.
    """
    grid_size = validate_integer(grid_size, "grid_size", minimum=2)
    if scoring_policy is None:
        scoring_policy = DeficitScoringPolicy()
    elif not isinstance(scoring_policy, DeficitScoringPolicy):
        raise TypeError(
            "scoring_policy must be DeficitScoringPolicy or None; "
            f"received {type(scoring_policy).__name__}"
        )
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("performance_score_contour", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        coordinates = np.linspace(1.0, 4.0, grid_size)
        # Row r is [c[r // n], c[r % n]]: the second measure varies fastest.
        measures = np.column_stack(
            (np.repeat(coordinates, grid_size), np.tile(coordinates, grid_size))
        )
        deficits, factors = measure_to_deficit(
            measures, lower_limit=LOWER_LIMIT, upper_limit=UPPER_LIMIT
        )
        labels, scores = _label_and_score(deficits, scoring_policy)
        print(f"Grid shape: ({grid_size}, {grid_size}), {measures.shape[0]} rows", flush=True)
        print(f"Automatic normalization factors (limit spans): {factors.tolist()}", flush=True)
        print(f"Good rows (both deficits <= 0): {int(np.count_nonzero(labels))}", flush=True)
        print(f"Score range: [{float(scores.min())!r}, {float(scores.max())!r}]", flush=True)
        examples = np.array([[2.5, 2.5], [4.0, 4.0]])
        example_deficits, _ = measure_to_deficit(
            examples, lower_limit=LOWER_LIMIT, upper_limit=UPPER_LIMIT
        )
        example_labels, example_scores = _label_and_score(example_deficits, scoring_policy)
        for measure, deficit, label, score in zip(
            examples, example_deficits, example_labels, example_scores, strict=True
        ):
            print(
                f"Measures {measure.tolist()}: deficits {deficit.tolist()}, "
                f"{'good' if label else 'bad'}, score {float(score)!r}",
                flush=True,
            )
        print(
            "The labels come from the deficits alone; the scores only rank the designs.",
            flush=True,
        )
        grid = ScoreGrid(
            measures=measures,
            deficits=deficits,
            labels=labels,
            scores=scores,
            grid_shape=(grid_size, grid_size),
            scoring_policy=scoring_policy,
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
                    _draw_contours(figure.subplots(), coordinates, grid)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "score_contour.png")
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
    return grid


def _label_and_score(
    deficits: FloatArray, policy: DeficitScoringPolicy
) -> tuple[BoolArray, FloatArray]:
    """Return the good/bad labels and the scores of deficit rows under one policy.

    Parameters
    ----------
    deficits : numpy.ndarray of shape (n_rows, 2)
        Normalized deficits.
    policy : DeficitScoringPolicy
        Weights, scoring rules, and scorer options.

    Returns
    -------
    labels : numpy.ndarray of bool, shape (n_rows,)
        True where every deficit is at most zero.
    scores : numpy.ndarray of shape (n_rows,)
        Ranking score of each row.
    """
    return deficit_to_label_score(
        deficits,
        policy.deficit_weight,
        score_good=policy.score_good,
        score_bad=policy.score_bad,
        score_good_options=policy.score_good_options,
        score_bad_options=policy.score_bad_options,
    )


def _draw_contours(axes: Axes, coordinates: FloatArray, grid: ScoreGrid) -> None:
    """Draw the score contours over the two measures, with labels and a colorbar.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    coordinates : numpy.ndarray of shape (n,)
        Values of each measure.
    grid : ScoreGrid
        Result whose scores are drawn.

    Notes
    -----
    The contour value ``Z[i, j]`` is the score of the row with the first measure ``c[j]`` and
    the second measure ``c[i]``, so ``Z`` is the transposed score matrix. The score is signed
    (negative for good rows, positive for bad rows), so it takes the signed colormap with
    limits symmetric about zero: the zero level is grey, and equal magnitudes of both signs
    have equal lightness. Negative levels are dashed, and the thicker zero level traces the
    boundary of the satisfying square for the default policy.
    """
    from designoptpy.core.plotting.figures import use_exact_decimal_ticks
    from designoptpy.core.plotting.style import SIGNED_COLORMAP, text_color

    size = grid.grid_shape[0]
    values = grid.scores.reshape(size, size).T
    contours = axes.contour(
        coordinates,
        coordinates,
        values,
        levels=list(CONTOUR_LEVELS),
        cmap=SIGNED_COLORMAP,
        vmin=-1.5,
        vmax=1.5,
        linestyles=["--" if level < 0.0 else "-" for level in CONTOUR_LEVELS],
        linewidths=[2.4 if level == 0.0 else 1.2 for level in CONTOUR_LEVELS],
    )
    # Every second level carries its value at the base text size, so the labels do not crowd
    # where the lines run close together. Each label takes a shade of its line with a 4.5:1
    # contrast on white. Math text draws the minus sign as the axes do.
    axes.clabel(
        contours,
        levels=list(LABELED_LEVELS),
        fmt=lambda level: f"${level:g}$",
        colors=[
            text_color((float(red), float(green), float(blue)))
            for red, green, blue, _ in contours.to_rgba(np.array(LABELED_LEVELS))
        ],
    )
    # Proportional spacing places each level line at its score on the colorbar.
    axes.figure.colorbar(contours, ax=axes, label="score", spacing="proportional")
    axes.set_aspect("equal")
    axes.set_xlabel("first measure")
    axes.set_ylabel("second measure")
    axes.set_title("Requirement score;\nthe good/bad label uses both deficits")
    # The labels of an axis share the fewest decimals: 1, 1.5, 2.
    use_exact_decimal_ticks(axes.figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Map a grid of two measures to deficits, labels, and scores, record the run below "
            "RESULTS in the current folder, and show the figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
