# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the largest probability ratio wins a Parzen search step.

Run ``python examples/simple_examples/tree_parzen_estimator.py`` from ``designoptpy``.
The tree-structured Parzen estimator (TPE) minimizes ``f(x) = (x - 4)**2``
on the integers from 0 through 8. The initial designs 0, 1, 2 and 7 cost
16, 9, 4 and 9. The lowest quarter contains only 2. The solver draws five
candidates from the model of that group. It evaluates the candidate with
the largest probability ratio between that model and the model of the rest.

Each model averages Gaussian kernels at its observations and a broad
kernel at 4 with standard deviation 9. The integer bins span [-0.5, 8.5].
Each observation uses its larger gap to a neighboring center as its standard
deviation, with a floor of ``9 / (number of kernels + 1)``.
For the lower group, the gap from 2 to 4 is 2 and the floor raises it to 3.
For the rest, the centers 0, 1 and 7 have gaps 1, 3 and 3. The floor is 1.8.
The example integrates each kernel over the candidate bins and checks the
ratios against the recorded scores. See :mod:`designoptpy.point.methods.tree_parzen_estimator`.

The script saves text and a figure in ``RESULTS/tree_parzen_estimator/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the recorded candidates in Python from ``designoptpy``::

    from examples.simple_examples.tree_parzen_estimator import run
    result = run(results_folder=None, keep_figures=True)
    step = result.history[0]
    print(step.candidate_points, step.log_ratios)
    print(step.trial_point, step.trial_value)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.special import ndtr

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    OptimizationProblem,
    SequentialModelResult,
    TreeParzenEstimatorIteration,
    TreeParzenEstimatorOptions,
    tree_parzen_estimator,
)


def _bin_probability(x: FloatArray, center: float, deviation: float) -> FloatArray:
    """Divide each unit bin's Gaussian mass by the mass of all admissible bins."""
    right = ndtr((x + 0.5 - center) / deviation)
    left = ndtr((x - 0.5 - center) / deviation)
    total = ndtr((8.5 - center) / deviation) - ndtr((-0.5 - center) / deviation)
    probability: FloatArray = (right - left) / total
    return probability


def _draw(
    figure: Figure, step: TreeParzenEstimatorIteration, lower: FloatArray, rest: FloatArray
) -> None:
    """Compare the two bin probabilities with their recorded ratio at each draw."""
    assert step.candidate_points is not None and step.log_ratios is not None
    order = np.argsort(step.candidate_points[:, 0])
    x = step.candidate_points[order, 0]
    positions = np.arange(len(x))
    ratios = np.exp(step.log_ratios[order])
    blue, orange, green = "#23649b", "#bb5c1e", "#147456"
    ink, gray = "#12283d", "#42566e"
    choice = step.trial_index
    winner = int(np.argmax(ratios))
    figure.suptitle(
        "Parzen search selects the draw with the largest ratio", y=0.97, color=ink, fontsize=22
    )
    figure.text(
        0.5,
        0.83,
        r"Minimize $f(x)=(x-4)^2$ over integers from 0 to 8.   "
        r"The starting costs are $f(0)=16$, $f(1)=9$, $f(2)=4$ and $f(7)=9$."
        "\n"
        r"The solver fits $\ell$ to the lowest-cost quarter ($x=2$) and $g$ to the rest.   "
        r"Both charts show only the five draws from $\ell$.",
        ha="center",
        fontsize=14,
        linespacing=1.5,
        color=gray,
    )
    probabilities = figure.add_axes((0.093, 0.275, 0.39, 0.405))
    scores = figure.add_axes((0.56, 0.275, 0.405, 0.405))
    for axes, title in (
        (probabilities, "Compare the two models"),
        (scores, r"Rank the draws by $\ell(x) / g(x)$"),
    ):
        axes.set_title(title, fontsize=17, color=ink, pad=32)
        axes.set_xticks(positions, [f"{value:g}" for value in x])
        axes.set_xlabel("Candidate $x$", color=ink)
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray)
        axes.set_axisbelow(True)
        axes.grid(False)
        axes.grid(axis="y", color="#dde4ed", linewidth=1)
        axes.axvspan(winner - 0.49, winner + 0.49, color="#dff2e9", zorder=0)

    probabilities.set_ylabel("Probability of drawing $x$", color=ink)
    probabilities.set_ylim(0, 0.185)
    probabilities.set_yticks([0, 0.05, 0.10, 0.15])
    probabilities.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    probabilities.bar(
        positions - 0.18, lower[order], 0.34, color=blue, label=r"Lowest-cost quarter $\ell$"
    )
    probabilities.bar(
        positions + 0.18,
        rest[order],
        0.34,
        color=orange,
        label="Rest $g$",
        hatch="///",
        edgecolor="white",
        linewidth=0,
    )
    probabilities.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        labelcolor=ink,
        frameon=False,
        ncols=2,
        fontsize=13,
    )
    for offset, probability, color in (
        (-0.18, lower[choice], blue),
        (0.22, rest[choice], "#994410"),
    ):
        probabilities.text(
            winner + offset,
            probability + 0.004,
            f"{probability:.1%}",
            color=color,
            ha="center",
            fontsize=12,
        )

    scores.set_ylim(0, 1.55)
    scores.set_yticks([0, 0.5, 1, 1.5])
    colors = [green if index == step.trial_index else "#7890ab" for index in order]
    bars = scores.bar(positions, ratios, width=0.63, color=colors)
    scores.bar_label(bars, fmt="%.2f", padding=4, color=ink, fontsize=14)
    scores.axhline(1, color="white", linewidth=3.5)
    scores.axhline(
        1,
        color=ink,
        linestyle="--",
        linewidth=1.5,
    )
    scores.text(
        0,
        1.06,
        r"$\ell = g$",
        color=gray,
        ha="center",
        fontsize=13,
    )
    figure.text(
        0.288,
        0.095,
        r"At $x=2$, $\ell$ peaks, but $g$ is nearly as large."
        "\n"
        r"At $x=4$, $g$ falls more than $\ell$ does.",
        ha="center",
        color=ink,
        linespacing=1.5,
    )
    figure.text(
        0.76,
        0.095,
        f"At $x={step.trial_point[0]:g}$, {lower[choice]:.2%} / {rest[choice]:.2%} "
        f"gives {ratios.max():.2f}.\n"
        f"The solver evaluates only this draw. Its cost is {step.trial_value:g}.",
        ha="center",
        color=ink,
        linespacing=1.5,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SequentialModelResult:
    """Run one Parzen search step and compare five integer candidates.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording the run.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    SequentialModelResult
        Initial observations, recorded scores and the one evaluated trial.

    Raises
    ------
    ArithmeticError
        The recorded split, scores or trial differ from the worked example.
    """
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 4) ** 2, [[0], [1], [2], [7]], [0], [8], integer_variables=[0]
    )
    options = TreeParzenEstimatorOptions(
        gamma=0.25, n_startup=4, n_candidates=5, max_iterations=1, rng=19
    )
    result = tree_parzen_estimator(problem, options=options)
    step = result.history[0]
    assert isinstance(step, TreeParzenEstimatorIteration)
    assert step.candidate_points is not None and step.log_ratios is not None
    ranked = result.observed_points[step.ranked_indices, 0]
    if step.split_index != 1 or ranked[0] != 2 or set(ranked[1:]) != {0, 1, 7}:
        raise ArithmeticError("Only x = 2 should enter the lowest quarter.")

    x = step.candidate_points[:, 0]
    prior = _bin_probability(x, 4, 9)
    lower = (_bin_probability(x, 2, 3) + prior) / 2
    rest = (
        _bin_probability(x, 0, 1.8) + _bin_probability(x, 1, 3) + _bin_probability(x, 7, 3) + prior
    ) / 4
    if not (
        np.allclose(lower / rest, np.exp(step.log_ratios))
        and x[np.argmax(lower)] == 2
        and x[np.argmax(lower / rest)] == step.trial_point[0] == 4
        and result.counts.objective == 5
    ):
        raise ArithmeticError("The ratio must select x = 4 for the fifth evaluation.")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("tree_parzen_estimator", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The lowest quarter contains {ranked[:1]}. The rest are {ranked[1:]}.")
            print("  x     Lower      Rest     Ratio")
            for value, low, other in zip(x, lower, rest, strict=True):
                print(f"{value:3g}  {low:8.2%}  {other:8.2%}  {low / other:8.3f}")
            print(f"The largest ratio selects x = {step.trial_point[0]:g}.")
            print(f"The trial costs {step.trial_value:g}. The run stops at its iteration limit.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(12, 7.5), layout="none")
                    _draw(figure, step, lower, rest)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "tree_parzen_estimator.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one Parzen probability ratio decision.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
