# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why Hyperband starts fresh after a cheap evaluation reverses the ranking.

Minimize the squared error ``(x - r/4)²`` on [0, 1]. The resource r sets
the cost of each evaluation. The target uses r = 4, so its minimum is at
x = 1. Cheaper evaluations favor smaller x.

One run of successive halving forms a bracket. A rung evaluates its designs
at the same resource. Here the best half advance, rounded down, and the
resource doubles. The first rung favors x near 0.25. It drops x = 0.999
and promotes two designs. At r = 2, x = 0.433 overtakes x = 0.230.
Each promotion costs the full new resource. Testing the first finalist
at r = 4 costs four units even after its evaluation at r = 2.

Hyperband starts each later bracket with fresh designs at a higher resource.
The last bracket tests all its draws at full resource. Its draw x = 0.925
wins among the five full tests. The discarded x = 0.999 lies closer to 1
and would beat it at r = 4. The solver never ran that test.
The design labels round to three decimal places.
See :mod:`designoptpy.point.methods.successive_halving` for the schedule.

Try brackets="single" in a separate call to successive_halving with the
same problem and seed. Which design wins without fresh starts?
The history views leave gaps until full-resource values are available.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip recording. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.point import (
    Bounds,
    MultiFidelityProblem,
    OptimizationStatus,
    SuccessiveHalvingOptions,
    SuccessiveHalvingResult,
    successive_halving,
)


def _draw(figure: Figure, result: SuccessiveHalvingResult) -> None:
    """Connect repeated designs and show the charge for each recorded rung."""
    ink, gray = "#12283d", "#42566e"
    blue, green = "#205d94", "#08634e"
    figure.suptitle("Why Hyperband starts fresh", y=0.98, fontsize=23, color=ink)
    figure.text(
        0.5,
        0.902,
        r"Minimize $(x - r/4)^2$.  Doubling resource $r$ moves the best $x$ from 0.25 to 0.5 to 1.",
        ha="center",
        fontsize=15,
        color=gray,
    )
    figure.text(
        0.5,
        0.853,
        "Diamonds mark row winners. Lines link promotions. Green rows use $r = 4$. "
        "The ring marks the final winner.",
        ha="center",
        fontsize=13,
        color=gray,
    )
    axes = figure.add_axes((0.025, 0.204, 0.95, 0.612))
    axes.set(xlim=(-0.83, 1.61), ylim=(6.75, -1.3))
    axes.set_axis_off()
    for x, label in (
        (-0.71, "Bracket"),
        (-0.44, "Designs"),
        (-0.17, "$r$"),
        (0.5, "Design $x$"),
        (1.33, r"Cost = designs${}\times r$"),
    ):
        axes.text(x, -1.02, label, ha="center", color=ink, fontsize=15)
    for x in np.linspace(0, 1, 5):
        axes.text(x, -0.51, f"{x:g}", color=gray, ha="center", fontsize=12)

    first, second = result.rungs[:2]
    for index, rung in enumerate(result.rungs):
        bracket = first.bracket - rung.bracket + 1
        y = index + 0.55 * (bracket - 1)
        full = rung.resource == result.multi_fidelity_problem.max_resource
        color = green if full else blue
        if full:
            axes.axhspan(y - 0.43, y + 0.43, color="#e5f4ee", zorder=0)
        if rung.rung == 0:
            axes.text(-0.71, y, str(bracket), ha="center", va="center", color=ink)
        else:
            axes.vlines(rung.designs[:, 0], y - 1, y, lw=2.8, color=blue, zorder=2)
        n = len(rung.designs)
        label = f"{n} new" if rung.rung == 0 else f"{n} promoted"
        axes.text(-0.44, y, label, ha="center", va="center", color=gray)
        axes.text(-0.17, y, f"{rung.resource:g}", ha="center", va="center", color=color)
        axes.hlines(y, 0, 1, color="#b4c3ce", lw=1.2, zorder=1)
        axes.plot(
            rung.designs[:, 0], np.full(n, y), "o", ms=11, mfc="white", mec=gray, mew=2, zorder=3
        )
        x = rung.point[0]
        axes.plot(x, y, "D", color=color, ms=14, mec="white", mew=1.4, zorder=4)
        winner = full and rung.objective_value == result.objective_value
        if winner:
            axes.plot(x, y, "o", ms=24, mfc="none", mec=green, mew=2, zorder=5)
        axes.annotate(
            f"{x:.3f}",
            (x, y),
            xytext=(-17 if winner else 13, 0),
            textcoords="offset points",
            ha="right" if winner else "left",
            va="center",
            color=color,
            fontsize=13,
            bbox={"fc": "#e5f4ee" if full else "white", "ec": "none", "pad": 1},
        )
        axes.text(
            1.33,
            y,
            rf"${n} \times {rung.resource:g} = {n * rung.resource:g}$",
            ha="center",
            va="center",
            color=color,
        )

    dropped = first.designs[:, 0].max()
    axes.annotate(
        f"{dropped:.3f}",
        (dropped, 0),
        xytext=(-12, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=13,
        color=gray,
        bbox={"fc": "white", "ec": "none", "pad": 1},
    )
    figure.text(
        0.5,
        0.164,
        f"At $r = 1$, $x = {first.point[0]:.3f}$ leads. "
        f"At $r = 2$, $x = {second.point[0]:.3f}$ overtakes it.",
        ha="center",
        color=ink,
        fontsize=14,
    )
    figure.text(
        0.5,
        0.124,
        f"The cheapest test drops $x = {dropped:.3f}$. "
        f"At $r = 4$, it would beat $x = {result.point[0]:.3f}$.",
        ha="center",
        color=ink,
        fontsize=14,
    )
    figure.text(
        0.5,
        0.066,
        "Later brackets start fresh at higher resources. "
        f"Bracket 3 wins with $x = {result.point[0]:.3f}$.",
        ha="center",
        color=green,
        fontsize=15,
    )
    figure.text(
        0.5,
        0.022,
        f"Total cost for {result.counts.objective} evaluations "
        f"is {result.counts.resource:g} units. "
        "Each promotion costs the full new resource.",
        ha="center",
        fontsize=13,
        color=gray,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> SuccessiveHalvingResult:
    """Run the lesson and compare the result with the known solution.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save each replay alongside its still image.

    Returns
    -------
    SuccessiveHalvingResult
        Evaluated designs, rung values, resource charges and best full-resource observation.

    Raises
    ------
    ArithmeticError
        A recorded decision disagrees with the worked example.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("successive_halving", results_folder=Path(results_folder))
    ) as archive:
        problem = MultiFidelityProblem(
            lambda x, r: (x[:, 0] - r / 4) ** 2,
            Bounds(np.array([0.0]), np.array([1.0])),
            min_resource=1,
            max_resource=4,
        )
        options = SuccessiveHalvingOptions(reduction_factor=2, rng=225)
        result = successive_halving(problem, options=options)
        explain_steps(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        return result


def explain_steps(result: SuccessiveHalvingResult) -> None:
    """Trace the decisions and check the recorded result."""
    if result.status is not OptimizationStatus.EVALUATIONS_COMPLETED or len(result.rungs) != 6:
        raise ArithmeticError("The illustration requires all six rungs of Hyperband.")
    first, second, *_, final = result.rungs
    low_cost = (first.designs[:, 0] - 0.25) ** 2
    promoted = np.argsort(low_cost)[: len(first.designs) // 2]
    print("Predicted promotions from the cheap ranking", first.designs[promoted, 0])
    if not np.array_equal(first.designs[promoted], second.designs):
        raise ArithmeticError("The two best designs at resource one must advance.")
    if not (
        second.designs[0, 0] == first.point[0]
        and second.values[0] > second.values[1]
        and first.designs[:, 0].max() > result.point[0]
        and first.designs[:, 0].max() not in second.designs[:, 0]
        and sum(
            len(r.designs)
            for r in result.rungs
            if r.resource == result.multi_fidelity_problem.max_resource
        )
        == 5
        and final.objective_value == result.objective_value
        and result.counts.resource == 34
    ):
        raise ArithmeticError("The two survivors must switch rank and the last bracket must win.")

    for rung in result.rungs:
        if rung.rung == 0:
            print(f"Start a new bracket with {len(rung.designs)} fresh designs.")
        print(
            f"  At r = {rung.resource:g}, the rung costs "
            f"{len(rung.designs) * rung.resource:g} units. "
            f"x = {rung.point[0]:.3f} gives the lowest error {rung.objective_value:.5f}."
        )
    print(f"The first rung drops x = {first.designs[:, 0].max():.3f}.")
    print(f"The lead switches from x = {first.point[0]:.3f} to x = {second.point[0]:.3f}.")
    print(f"Among full tests, bracket 3 wins at x = {result.point[0]:.3f}.")
    print("The discarded design lies closer to 1 and would win at full resource.")
    print(f"{result.counts.objective} evaluations cost {result.counts.resource:g} units.")
    print(result.status.value, "Best full test", result.objective_value, "Minimum 0 at x = 1")


def plot_run(
    result: SuccessiveHalvingResult,
    folder: Path | None,
    *,
    show_figures: bool,
    keep_figures: bool,
    save_gifs: bool,
    animate: bool,
) -> None:
    """Draw the recorded run and its decision figures."""
    from designoptpy.point import plotting as plots

    with plots.plot_session(
        folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
    ) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record("progress", plots.plot_objective_value_progress_nd(result, animate=animate))
        for i, summary in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{i}", summary)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(12.6, 9.3), layout="none")
            _draw(figure, result)
        record("selection", figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--static", action="store_true", help="disable animation and sliders")
    parser.add_argument("--no-gif", action="store_true", help="skip GIF export")
    args = parser.parse_args()
    run(
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
