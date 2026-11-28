# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Show the order in which a solution-compensation evaluator visits the A-space designs.

Run from designoptpy with ``python examples/research_studies/compensation_evaluation_order.py``.

Problem. A solution-compensation evaluator receives a batch of A-space designs. The A-space
holds the early-decision variables; the B-space holds the late-decision (compensation)
variables. For each A-space design, the evaluator searches for B-space values that meet the
requirements. It visits the A-space designs along a path, so that a design that is evaluated
next can start its B-space search from a nearby design that was evaluated before. This start
is a warm start. The study draws this path for 20 random designs and links the next design to
the evaluated design that would give its warm start.

Assumptions. The A-space is the unit square ``[0, 1]^2``. The labels are assigned by hand in
visit order: the first 11 visited designs are evaluated, with the validity
``DEFAULT_EVALUATED_VALIDITY``, and the other designs are not evaluated yet. A valid design is
good and physically feasible. The study runs no compensation search; it shows the visit order
and the warm-start rule only.

The path rule. :func:`designoptpy.core.regions.sort_min_distance` scales the coordinates to
the unit box of the sample range. From the start row, it moves to the nearest unvisited row
(Euclidean distance) until it has visited every row; a tie takes the lower row. A rule that
takes the best choice at each step, without planning later steps, is a greedy rule. With
several starts, the function keeps the path whose longest segment is shortest (the bottleneck
criterion). One start, the default of the evaluator, gives the single greedy path.

The warm-start rule. The evaluator keeps a store of evaluated designs. By default, the store
holds only valid designs, so the next design links to the nearest valid evaluated design.
``include_invalid_in_closest=True`` also admits bad or physically infeasible designs, so the
next design links to the nearest evaluated design of any label.

The figure illustrates these options of
:class:`designoptpy.sso.CompensationEvaluator`: ``a_space_order_starts`` (number of path
starts, default 1), ``a_space_normalize_dimensions`` (unit coordinates, default true),
``use_closest_evaluated`` (warm starts from the store, default true), and
``include_invalid_in_closest`` (default false).

Theory. A short segment means that the next A-space design is close to an evaluated one. When
the compensation varies smoothly with the A-space design, the B-space values of that design
are then a useful start. Proximity does not prove that the start meets the requirements: the
evaluator evaluates every start again at the new A-space design.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
one line for each visit position (position, row, segment length, and status), the next
design, and its nearest eligible evaluated design. It records the console output in a new
``RESULTS/compensation_evaluation_order/<timestamp>`` folder below the current folder and
saves the figure ``evaluation_order.png`` and ``Results.json``, the settings and the printed
values. Then it shows the figure and waits until its window closes. ``results_folder=None``,
or the script option ``--no-save``, writes no file. ``show_figures=False``, or
``--no-show``, opens no window.

Interactive path. Import the module and compare both warm-start rules without a figure:

>>> from examples.research_studies.compensation_evaluation_order import run
>>> store_valid = run(results_folder=None, show_figures=False)  # doctest: +SKIP
>>> store_all = run(  # doctest: +SKIP
...     include_invalid_in_closest=True, results_folder=None, show_figures=False
... )

Compare ``store_valid.nearest_index`` with ``store_all.nearest_index``. Change
``evaluated_validity`` and watch the warm start move.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.regions import sort_min_distance
from designoptpy.core.sampling import random_sample
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Validity of the evaluated designs in visit order: true is valid (good and physically
#: feasible), false is bad or physically infeasible. Its length is the number of evaluated
#: designs.
DEFAULT_EVALUATED_VALIDITY: Final[tuple[bool, ...]] = (
    True,
    False,
    True,
    True,
    False,
    False,
    True,
    True,
    False,
    True,
    False,
)


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationOrderIllustration(ImmutableArrayRecord):
    """Store the designs, the visit order, the labels, and the warm-start link of one run.

    Attributes
    ----------
    samples : FloatArray
        A-space designs of shape ``(n_samples, 2)`` in ``[0, 1]^2``, one design per row.
    order : IntArray
        Zero-based sample rows of shape ``(n_samples,)`` in visit order.
    path_distance : FloatArray
        Segment lengths of shape ``(n_samples,)``, indexed by visit position (not by sample
        row): entry ``k`` is the length of the segment that enters row ``order[k]``, in the
        unit coordinates of the sample range. Entry 0 is 0.
    is_evaluated : BoolArray
        Evaluation flags of shape ``(n_samples,)``, one per sample row.
    is_valid : BoolArray
        Validity flags of shape ``(n_samples,)``, one per sample row; false for every
        unevaluated row.
    next_index : int
        Sample row of the next design, at visit position ``len(evaluated_validity)``
        (zero-based).
    nearest_index : int or None
        Sample row of the nearest eligible evaluated design; None when no evaluated design is
        eligible.
    nearest_distance : float or None
        Euclidean distance from the next design to ``nearest_index``, in the unit coordinates
        of ``[0, 1]^2``; None when ``nearest_index`` is None.
    """

    samples: FloatArray
    order: IntArray
    path_distance: FloatArray
    is_evaluated: BoolArray
    is_valid: BoolArray
    next_index: int
    nearest_index: int | None
    nearest_distance: float | None


def _checked_validity(evaluated_validity: Sequence[bool], n_samples: int) -> tuple[bool, ...]:
    """Return the validity labels after the input checks.

    Parameters
    ----------
    evaluated_validity : Sequence[bool]
        Candidate validity labels of the evaluated designs, in visit order.
    n_samples : int
        Validated number of designs, at least 2.

    Returns
    -------
    tuple of bool
        The labels as a tuple.

    Raises
    ------
    TypeError
        If ``evaluated_validity`` is not a sequence, or an entry is not a ``bool``.
    ValueError
        If ``evaluated_validity`` has fewer than 1 or more than ``n_samples - 1`` entries. At
        least one design must remain to be the next design.
    """
    if isinstance(evaluated_validity, (str, bytes)) or not isinstance(evaluated_validity, Sequence):
        raise TypeError(
            "evaluated_validity must be a sequence of Booleans; "
            f"received {type(evaluated_validity).__name__}"
        )
    labels = tuple(evaluated_validity)
    for label in labels:
        if not isinstance(label, bool):
            raise TypeError(
                f"evaluated_validity entries must be Booleans; received {type(label).__name__}"
            )
    if not 1 <= len(labels) <= n_samples - 1:
        raise ValueError(
            f"evaluated_validity must have between 1 and {n_samples - 1} entries; "
            f"received {len(labels)}"
        )
    return labels


def run(
    *,
    n_samples: int = 20,
    evaluated_validity: Sequence[bool] = DEFAULT_EVALUATED_VALIDITY,
    include_invalid_in_closest: bool = False,
    rng: np.random.Generator | int | None = 7,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> EvaluationOrderIllustration:
    """Draw random A-space designs, order them, label them, and find the warm start.

    The function draws ``n_samples`` uniform designs in ``[0, 1]^2``, orders them with
    ``sort_min_distance(samples, 1)``, and marks the first ``len(evaluated_validity)`` visited
    designs as evaluated, with the given validity. The design at the next visit position is
    the next design. The function then finds the eligible evaluated design that is nearest to
    it and prints the order, the next design, and that warm start.

    Parameters
    ----------
    n_samples : int, default=20
        Number of A-space designs; an integer of at least 2.
    evaluated_validity : Sequence[bool], default=DEFAULT_EVALUATED_VALIDITY
        Validity of the evaluated designs in visit order, with 1 to ``n_samples - 1``
        entries. True is valid (good and physically feasible); false is bad or physically
        infeasible.
    include_invalid_in_closest : bool, default=False
        False makes only valid evaluated designs eligible as warm starts, as the default store
        of the evaluator. True makes every evaluated design eligible.
    rng : numpy.random.Generator, int, or None, default=7
        Source of the design draws, converted once with ``numpy.random.default_rng``. An
        integer seed gives reproducible designs. A Generator is used directly and advances.
        None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/compensation_evaluation_order/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, the figure
        ``evaluation_order.png``, and ``Results.json`` with the settings and the printed
        values. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    EvaluationOrderIllustration
        Designs, visit order, segment lengths, labels, the next design, and its warm start.

    Raises
    ------
    TypeError
        If ``n_samples`` is not an integer, ``evaluated_validity`` is not a sequence of
        Booleans, ``include_invalid_in_closest``, ``show_figures``, or ``keep_figures`` is not
        a Boolean, or ``numpy.random.default_rng`` rejects the type of ``rng``.
    ValueError
        If ``n_samples`` is below 2, ``evaluated_validity`` has fewer than 1 or more than
        ``n_samples - 1`` entries, or ``numpy.random.default_rng`` rejects the value of
        ``rng``. These checks run before the run folder is created.

    Notes
    -----
    The A-space bounds are ``[0, 1]^2``, so the unit coordinates of the warm-start ranking
    equal the raw coordinates. A tie between two eligible designs takes the earlier visit
    position. Without an eligible design, the next design has no warm start, and the run
    prints ``no evaluated design can start the next design``. A figure that fails to draw or
    save is closed before the error propagates.
    """
    n_samples = validate_integer(n_samples, "n_samples", minimum=2)
    validity = _checked_validity(evaluated_validity, n_samples)
    for name, switch in (
        ("include_invalid_in_closest", include_invalid_in_closest),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    # An invalid seed fails here, before the run folder exists.
    generator = np.random.default_rng(rng)
    seed = rng if isinstance(rng, int) and not isinstance(rng, bool) else None
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("compensation_evaluation_order", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        samples = random_sample(Box(np.zeros(2), np.ones(2)), n_samples, rng=generator)
        # One start and unit coordinates: the defaults a_space_order_starts=1 and
        # a_space_normalize_dimensions=True of the compensation evaluator.
        order, path_distance = sort_min_distance(samples, 1)
        evaluated_count = len(validity)
        is_evaluated = np.zeros(n_samples, dtype=bool)
        is_evaluated[order[:evaluated_count]] = True
        is_valid = np.zeros(n_samples, dtype=bool)
        is_valid[order[:evaluated_count]] = validity
        next_index = int(order[evaluated_count])
        # Eligible rows in visit order; argmin takes the first minimum, the earlier position.
        eligible = [
            int(row)
            for row in order[:evaluated_count]
            if include_invalid_in_closest or is_valid[row]
        ]
        nearest_index: int | None = None
        nearest_distance: float | None = None
        if eligible:
            distances = np.linalg.norm(samples[eligible] - samples[next_index], axis=1)
            best = int(np.argmin(distances))
            nearest_index = eligible[best]
            nearest_distance = float(distances[best])
        illustration = EvaluationOrderIllustration(
            samples=samples,
            order=order,
            path_distance=path_distance,
            is_evaluated=is_evaluated,
            is_valid=is_valid,
            next_index=next_index,
            nearest_index=nearest_index,
            nearest_distance=nearest_distance,
        )
        _print_illustration(illustration, include_invalid_in_closest=include_invalid_in_closest)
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
                    _draw_order(
                        figure.subplots(),
                        illustration,
                        include_invalid_in_closest=include_invalid_in_closest,
                    )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "evaluation_order.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="compensation_evaluation_order",
                elapsed_seconds=elapsed,
                settings={
                    "n_samples": n_samples,
                    "evaluated_validity": list(validity),
                    "include_invalid_in_closest": include_invalid_in_closest,
                    "seed": seed,
                },
                results={
                    "order": illustration.order,
                    "path_distance": illustration.path_distance,
                    "next_index": next_index,
                    "nearest_index": nearest_index,
                    "nearest_distance": nearest_distance,
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return illustration


def _print_illustration(
    illustration: EvaluationOrderIllustration, *, include_invalid_in_closest: bool
) -> None:
    """Print the visit table, the next design, and its warm start.

    Parameters
    ----------
    illustration : EvaluationOrderIllustration
        Result of one run.
    include_invalid_in_closest : bool
        Warm-start rule of the run; it names the eligible designs in the printed text.

    Returns
    -------
    None
        No return value. The function prints to standard output with ``flush=True``.
    """
    print("position  row  segment length  status", flush=True)
    for position, row in enumerate(illustration.order):
        if not illustration.is_evaluated[row]:
            status = "unevaluated"
        elif illustration.is_valid[row]:
            status = "valid"
        else:
            status = "invalid"
        print(
            f"{position + 1:8d}  {int(row):3d}  {illustration.path_distance[position]:14.4f}  "
            f"{status}",
            flush=True,
        )
    next_design = illustration.samples[illustration.next_index]
    print(
        f"Next design: row {illustration.next_index} at "
        f"({next_design[0]:.4f}, {next_design[1]:.4f})",
        flush=True,
    )
    if illustration.nearest_index is None:
        print("no evaluated design can start the next design", flush=True)
        return
    nearest = illustration.samples[illustration.nearest_index]
    kind = "evaluated" if include_invalid_in_closest else "valid evaluated"
    print(
        f"Nearest {kind} design (warm start): row {illustration.nearest_index} at "
        f"({nearest[0]:.4f}, {nearest[1]:.4f}), distance {illustration.nearest_distance:.4f}",
        flush=True,
    )


def _draw_order(
    axes: Axes, illustration: EvaluationOrderIllustration, *, include_invalid_in_closest: bool
) -> None:
    """Draw the path, the three design classes, the visit labels, and the warm-start link.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    illustration : EvaluationOrderIllustration
        Result of one run.
    include_invalid_in_closest : bool
        Warm-start rule of the run; it names the link in the legend.

    Returns
    -------
    None
        The function adds the artists, the axis labels, the grid, and one legend below the
        axes.

    Notes
    -----
    The dashed path joins the evaluated designs in visit order. The solid link joins the next
    design to its warm start; it is absent without a warm start. Valid designs are green filled
    circles, invalid designs red crosses, and unevaluated designs blue open circles, so the
    classes differ by marker shape as well as by color. Each design carries its one-based visit
    position with a white halo. The markers are not clipped at the axes edges, so a design
    on the boundary of ``[0, 1]^2`` stays whole.
    """
    from matplotlib import patheffects

    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, ITEM_COLORS, NEUTRAL_COLOR

    samples = illustration.samples
    order = illustration.order
    evaluated_path = samples[order[illustration.is_evaluated[order]]]
    axes.plot(
        evaluated_path[:, 0],
        evaluated_path[:, 1],
        linestyle="--",
        linewidth=1.0,
        color=NEUTRAL_COLOR,
        label="path of the evaluated designs",
    )
    if illustration.nearest_index is not None:
        link = samples[[illustration.next_index, illustration.nearest_index]]
        kind = "evaluated" if include_invalid_in_closest else "valid evaluated"
        axes.plot(
            link[:, 0],
            link[:, 1],
            linestyle="-",
            linewidth=2.0,
            color=NEUTRAL_COLOR,
            label=f"nearest {kind} design (warm start)",
        )
    valid = samples[illustration.is_valid]
    invalid = samples[illustration.is_evaluated & ~illustration.is_valid]
    unevaluated = samples[~illustration.is_evaluated]
    axes.plot(
        valid[:, 0],
        valid[:, 1],
        linestyle="none",
        marker="o",
        markersize=7,
        color=GOOD_COLOR,
        clip_on=False,
        label="valid designs (good and physically feasible)",
    )
    axes.plot(
        invalid[:, 0],
        invalid[:, 1],
        linestyle="none",
        marker="x",
        markersize=9,
        markeredgewidth=2.0,
        color=BAD_COLOR,
        clip_on=False,
        label="bad or physically infeasible designs",
    )
    axes.plot(
        unevaluated[:, 0],
        unevaluated[:, 1],
        linestyle="none",
        marker="o",
        markersize=10,
        markeredgewidth=2.0,
        markerfacecolor="none",
        color=ITEM_COLORS[0],
        clip_on=False,
        label="unevaluated designs",
    )
    halo = [patheffects.withStroke(linewidth=2, foreground="white")]
    for position, row in enumerate(order):
        axes.text(
            samples[row, 0] + 0.01,
            samples[row, 1] + 0.01,
            str(position + 1),
            fontsize=10,
            horizontalalignment="left",
            verticalalignment="bottom",
            path_effects=halo,
        )
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    axes.set_aspect("equal")
    axes.set_xlabel("$a_{1}$")
    axes.set_ylabel("$a_{2}$")
    axes.minorticks_on()
    axes.grid(True, which="both", alpha=0.3)
    # One column keeps the legend inside the width of the square figure.
    axes.figure.legend(loc="outside lower center", ncols=1, fontsize="small")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Draw the visit order and the warm start of a solution-compensation evaluator, "
            "record the run below RESULTS in the current folder, and show the figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
