# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 08: compare labels and box searches under all four Omega requirement-space rules.

Each rule combines performance satisfaction and physical feasibility into acceptable and
useful labels. Acceptance controls trimming and sampled purity. Usefulness supports the
retained geometry and its useful measure.

Part 1 applies the four rules to four controlled designs. Part 2 searches a box under each
rule for a problem with two requirement groups: a design is good when its distance from
``[-1, -1, -1]`` is at most 2, and physically feasible when its distance from ``[1, 1, 1]``
is at most 3. A valid design is good and physically feasible. The lesson validates each box
with new uniform designs, prints the sampled purity and the useful fraction, and draws the
boxes beside both spheres.

The default call runs four searches with 300 samples and 20 iterations per phase.
:data:`FAST_FIRST_RUN` holds smaller settings for a first run::

    from examples.tutorials.tutorial_08_requirement_spaces import FAST_FIRST_RUN, run

    run(**FAST_FIRST_RUN)

``python tutorial_08_requirement_spaces.py --fast-first-run`` runs them from the command line.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, cast

import numpy as np

from designoptpy.core import MappingResult
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.evaluation import RequirementSpace, requirement_space_labels
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    LeannessPolicy,
    MappingEvaluator,
    optimize_box,
    sample_box,
)

if TYPE_CHECKING or __package__:
    from ._lesson_records import (
        ReferenceComparison,
        box_search_record,
        comparison_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )
else:
    from _lesson_records import (
        ReferenceComparison,
        box_search_record,
        comparison_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D

#: Center of the ball of good designs.
PERFORMANCE_CENTER: Final = np.array([-1.0, -1.0, -1.0])
#: Radius of the ball of good designs.
PERFORMANCE_RADIUS: Final = 2.0
#: Center of the ball of physically feasible designs.
PHYSICAL_CENTER: Final = np.array([1.0, 1.0, 1.0])
#: Radius of the ball of physically feasible designs.
PHYSICAL_RADIUS: Final = 3.0
#: Seed of the independent validation generator.
VALIDATION_SEED: Final = 29


def two_sphere_mapping(designs: FloatArray) -> MappingResult:
    """Return the distances of each design from the two sphere centers.

    Parameters
    ----------
    designs : FloatArray
        Finite real design matrix of shape (n_samples, 3), one design per row.

    Returns
    -------
    MappingResult
        ``performance``: the distance from ``[-1, -1, -1]``, shape (n_samples, 1).
        ``physical_feasibility``: the distance from ``[1, 1, 1]``, shape (n_samples, 1).

    Notes
    -----
    The two groups have separate measures and limits. A beam, for example, can meet its
    weight target and still exceed its stress limit. The raw distance becomes meaningful only
    with its limit: here the upper limits 2 and 3.
    """
    return MappingResult(
        performance=np.linalg.norm(designs - PERFORMANCE_CENTER, axis=1, keepdims=True),
        physical_feasibility=np.linalg.norm(designs - PHYSICAL_CENTER, axis=1, keepdims=True),
    )


def lesson_options(*, number_samples: int = 300, maximum_iterations: int = 20) -> BoxSsoOptions:
    """Return the box search settings of the lesson.

    Parameters
    ----------
    number_samples : int, default=300
        Positive number of designs per iteration.
    maximum_iterations : int, default=20
        Positive iteration limit of each phase, exploration and consolidation.

    Returns
    -------
    BoxSsoOptions
        ``number_samples`` per iteration, ``maximum_iterations`` in each phase with fixed
        iteration counts, leanness only at the end (``LeannessPolicy.END_ONLY``), and the
        candidate boxes before and after trimming saved for the ``IntervalBounds`` view. The
        lesson sets ``requirement_space`` per search.

    Raises
    ------
    TypeError, ValueError
        If ``BoxSsoOptions`` rejects a value.
    """
    return BoxSsoOptions(
        number_samples=number_samples,
        maximum_exploration_iterations=maximum_iterations,
        maximum_consolidation_iterations=maximum_iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        apply_leanness=LeannessPolicy.END_ONLY,
        save_candidate_box_before_trim=True,
        save_candidate_box_after_trim=True,
    )


class _FastFirstRun(TypedDict, total=False):
    """Keywords of :func:`run` for a fast first run.

    Attributes
    ----------
    options : BoxSsoOptions
        Search settings of every rule.
    """

    options: BoxSsoOptions


#: Smaller settings for a fast first run: 100 samples and 5 iterations per phase instead of
#: 300 and 20. Less search work can give smaller or less pure boxes.
FAST_FIRST_RUN: Final[_FastFirstRun] = {
    "options": lesson_options(number_samples=100, maximum_iterations=5)
}


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RequirementSpaceLesson(ImmutableArrayRecord):
    """Results of the requirement-space lesson.

    Attributes
    ----------
    labels : Mapping[str, tuple[BoolArray, BoolArray]]
        Part 1: for each rule name, the ``(acceptable, useful)`` labels of the rows
        good/feasible, good/infeasible, bad/feasible, and bad/infeasible.
    evaluator : MappingEvaluator
        Evaluator of the two-sphere problem.
    searches : Mapping[str, BoxOptimizationResult]
        Part 2: the box search of each requested rule, keyed by the rule name, in the given
        order.
    comparisons : Mapping[str, ReferenceComparison]
        Validation row of each box: volume, sampled purity, and useful fraction. The problem
        has no analytic box, so the reference and the ratio are ``None``.
    """

    labels: Mapping[str, tuple[BoolArray, BoolArray]]
    evaluator: MappingEvaluator
    searches: Mapping[str, BoxOptimizationResult]
    comparisons: Mapping[str, ReferenceComparison]


def _parsed_rules(
    requirement_spaces: Sequence[RequirementSpace | str],
) -> tuple[RequirementSpace, ...]:
    """Return the requested rules as members, in the given order.

    Parameters
    ----------
    requirement_spaces : Sequence[RequirementSpace or str]
        Rules as members or names (choice-name rule), such as ``"omega2"``.

    Returns
    -------
    tuple[RequirementSpace, ...]
        The parsed rules.

    Raises
    ------
    TypeError
        If ``requirement_spaces`` is one text value instead of a sequence, or an entry is
        neither a member nor text.
    ValueError
        If the sequence is empty, an entry names no rule, or a rule repeats.
    """
    if isinstance(requirement_spaces, str):
        raise TypeError("requirement_spaces must be a sequence of rules, not one text value")
    rules = tuple(RequirementSpace.parse(item) for item in requirement_spaces)
    if not rules:
        raise ValueError("requirement_spaces must name at least one rule")
    if len(set(rules)) != len(rules):
        raise ValueError("requirement_spaces must not repeat a rule")
    return rules


def run(
    *,
    options: BoxSsoOptions | None = None,
    requirement_spaces: Sequence[RequirementSpace | str] = tuple(RequirementSpace),
    rng: np.random.Generator | int | None = 6,
    validation_samples: int = 10_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> RequirementSpaceLesson:
    """Compare the four Omega rules on fixed labels, then search a box under each rule.

    Part 1 applies each Omega rule to the same four controlled designs and prints the label
    table, one rule per line. The shared inputs make the label-combination policy directly
    visible.

    Part 2 searches a box from ``[0, 0, 0]`` in ``[-4, 4] ** 3`` under each requested rule.
    The initial design is valid: both distances are ``sqrt(3)``, about 1.732. The lesson
    prints one summary line per rule. It validates each box with new uniform designs from one
    separate generator and prints a table with the volume and the sampled purity of each box,
    then the useful fraction of each box. The figure ``requirement_space_boxes.png`` shows,
    per rule, the box beside the ball of good designs and the ball of physically feasible
    designs. A saved run also saves the convergence views of each search in
    ``metrics/<rule>``; they are closed at once and never shown. Last, the function prints
    the elapsed time and, with a run folder, writes ``Results.json``.

    Parameters
    ----------
    options : BoxSsoOptions, optional
        Search settings of every rule; the lesson replaces ``requirement_space`` per search.
        Omitted uses :func:`lesson_options`: 300 samples, 20 iterations per phase, and
        end-only leanness.
    requirement_spaces : Sequence[RequirementSpace or str], default=all four rules
        Rules of the box searches, in order. Names follow the choice-name rule. Compare
        ``("Omega1", "Omega0")`` to see the effect of physical feasibility on acceptance.
    rng : numpy.random.Generator, int, or None, default=6
        Start of the search generators: a Generator, an integer seed, or None for fresh
        entropy. The function converts it once with ``numpy.random.default_rng`` and gives each
        search a full copy of that start (``designoptpy.core.sampling.copy_generator``). All
        rules therefore start from the same state, and a supplied generator does not advance.
        A generator whose seed source is a user-defined ``ISeedSequence`` cannot be copied and
        raises ``TypeError``. NumPy's global random state stays unchanged.
    validation_samples : int, default=10000
        Positive number of uniform validation designs in each box.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_08_requirement_spaces/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output, the figure ``requirement_space_boxes.png``, a Portable Network
        Graphics (PNG) file, the convergence views in ``metrics/<rule>``, and
        ``Results.json``, the settings and numbers of the run. None writes no file. Source
        files are never copied.
    show_figures : bool, default=True
        Show the box figure in a window after the run folder closes. Without
        ``keep_figures``, the call waits until the user closes the window, and then closes the
        figure.
    keep_figures : bool, default=False
        Leave the box figure open in pyplot after the call returns, for further interaction,
        for example to rotate the 3-D views. With ``show_figures``, the window opens and the
        call returns without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``.

    Returns
    -------
    RequirementSpaceLesson
        The Part 1 labels, the evaluator, the box search of each rule, and the validation
        row of each box.

    Raises
    ------
    TypeError
        If ``requirement_spaces`` is one text value or holds an entry that is neither a rule
        nor text, or ``validation_samples`` is not an integer.
    ValueError
        If ``requirement_spaces`` is empty, names an unknown rule, or repeats a rule, or
        ``validation_samples`` is below one. These checks run before the run folder is
        created.

    Notes
    -----
    Good means every performance requirement is satisfied. Physically feasible means every
    physical feasibility requirement is satisfied. A valid design is both. The two groups have
    separate measures and limits, and the evaluator turns each measure into a deficit with
    its own limits. The limits give a raw value its meaning: a Boolean channel uses the limits
    1 and 1, and a signed constraint ``g(x) <= 0`` uses the limits ``-inf`` and 0.

    Acceptable rows count toward purity and survive acceptance trimming. Useful rows support
    the retained geometry during leanness, which removes geometry without useful sampled
    designs; this lesson applies it only at the end of the search. The rules return these
    Boolean expressions, where ``true`` includes every row:

    - Omega-0: ``(good, true)``. It ignores physical feasibility in both labels.
    - Omega-1: ``(good & feasible, true)``. It requires both conditions for acceptance.
    - Omega-2: ``(good, feasible)``. It keeps the two conditions separate.
    - Omega-3: ``(good | ~feasible, feasible)``. It requires good performance only for
      physically feasible rows.

    Omega-3 accepts infeasible rows so their poor performance does not trigger trimming.
    They remain not useful, so they do not support useful geometry or its measure.
    The rule changes labels; it does not change responses or prove physical feasibility.

    All rules start from the same generator state. This is the common random numbers
    technique: the differences between the boxes come from the rule, not from different
    random draws. No closed-form box exists for this problem, so the sampled purity (the
    fraction of acceptable validation designs) and the useful fraction (the fraction of useful
    validation designs) are the checks. Both are Monte Carlo estimates; a purity of one does
    not prove that every design of a box is acceptable.

    The fast first run uses 100 samples and 5 iterations per phase; the smaller search can
    return smaller or less pure boxes. With ``results_folder=None`` and both figure options
    false, no figure is drawn. A figure that fails to draw or save is closed before the error
    propagates.
    """
    started = time.perf_counter()
    rules = _parsed_rules(requirement_spaces)
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    options = lesson_options() if options is None else options
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_08_requirement_spaces", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Part 1: the four rules on four controlled designs.
        good = np.array([True, True, False, False])
        feasible = np.array([True, False, True, False])
        labels = {
            space.value: requirement_space_labels(space, good, feasible)
            for space in RequirementSpace
        }
        print("Rows: good/feasible, good/infeasible, bad/feasible, bad/infeasible")
        for name, (acceptable, useful) in labels.items():
            print(name, "acceptable", acceptable, "useful", useful)

        # Part 2: a box search under each rule.
        print(flush=True)
        evaluator = MappingEvaluator(
            two_sphere_mapping,
            performance_upper=PERFORMANCE_RADIUS,
            physical_upper=PHYSICAL_RADIUS,
        )
        print(
            "Good: distance from [-1, -1, -1] at most 2. Physically feasible: distance from "
            "[1, 1, 1] at most 3.",
            flush=True,
        )
        print(
            "Physical feasibility limits give the raw distance its meaning: here upper limit 3, "
            "no lower limit.",
            flush=True,
        )
        design_space = Box(np.full(3, -4.0), np.full(3, 4.0))
        initial_design = np.zeros(3)
        start = np.random.default_rng(rng)
        searches: dict[str, BoxOptimizationResult] = {}
        for rule in rules:
            # Every rule starts from a copy of one state: common random numbers.
            result = optimize_box(
                evaluator,
                initial_design,
                design_space,
                options=dataclasses.replace(options, requirement_space=rule),
                rng=copy_generator(start),
            )
            searches[rule.value] = result
            record = box_search_record(result)
            print(
                f"{rule.value} search: {result.termination_reason.value}, "
                f"{record['iterations']} iterations, {record['evaluated_rows']} evaluated "
                f"designs, box volume {np.prod(result.candidate_box.lengths):.4g}",
                flush=True,
            )

        # Independent validation: new uniform designs in each box, from one generator.
        validation = np.random.default_rng(VALIDATION_SEED)
        comparisons: dict[str, ReferenceComparison] = {}
        for rule in rules:
            box = searches[rule.value].candidate_box
            designs = sample_box(box, validation_samples, validation)
            evaluation = evaluator.evaluate(designs)
            is_good = np.all(evaluation.performance_deficit <= 0.0, axis=1)
            is_feasible = np.all(evaluation.physical_feasibility_deficit <= 0.0, axis=1)
            acceptable, useful = requirement_space_labels(rule, is_good, is_feasible)
            comparisons[rule.value] = reference_comparison(
                f"{rule.value} box",
                volume=float(np.prod(box.upper - box.lower)),
                reference_volume=None,
                labels=acceptable,
                validation_sample_count=validation_samples,
                useful=useful,
            )
        print_reference_comparisons(tuple(comparisons.values()))
        for name, row in comparisons.items():
            fraction = "-" if row.useful_fraction is None else f"{row.useful_fraction:.4f}"
            print(f"  Useful fraction of the {name} box: {fraction}", flush=True)
        print(
            "Omega0 ignores physical feasibility; Omega1 accepts only valid designs; Omega2 and "
            "Omega3 keep the performance search and use physical feasibility for usefulness and "
            "end-only leanness.",
            flush=True,
        )

        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_rgba
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.geometry import plot_sphere_3d
            from designoptpy.core.plotting.style import (
                GOOD_COLOR,
                ITEM_COLORS,
                NEUTRAL_COLOR,
                figure_style,
            )
            from designoptpy.sso.plotting import plot_box, plot_box_metrics

            # plt.ioff() keeps interactive mode from displaying a figure before the show step;
            # figure_style() gives the figures the font, sizes, and layout of the library.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    if archive is not None and archive.path is not None:
                        # The convergence views of four searches are many diagnostic figures.
                        # A saved run saves and closes them at once; they are never shown.
                        for name, result in searches.items():
                            plot_box_metrics(
                                result,
                                save_folder=archive.path / "metrics" / name,
                                close_after_saving=True,
                            )
                    columns = min(2, len(rules))
                    rows = math.ceil(len(rules) / columns)
                    # pyplot registers the figure, so plt.show() can display it in a window.
                    figure = plt.figure(figsize=(9.0, 4.0 * rows + 0.5))
                    figures.append(figure)
                    for index, (name, result) in enumerate(searches.items()):
                        axes = cast(
                            "Axes3D", figure.add_subplot(rows, columns, index + 1, projection="3d")
                        )
                        # A 50 x 50 surface grid suffices for these small panels and halves
                        # the drawing time of the eight surfaces.
                        plot_sphere_3d(
                            axes,
                            PERFORMANCE_CENTER,
                            PERFORMANCE_RADIUS,
                            number_points=50,
                            color=GOOD_COLOR,
                            alpha=0.1,
                        )
                        plot_sphere_3d(
                            axes,
                            PHYSICAL_CENTER,
                            PHYSICAL_RADIUS,
                            number_points=50,
                            color=ITEM_COLORS[3],
                            alpha=0.1,
                        )
                        plot_box(axes, result.candidate_box, color=ITEM_COLORS[0], alpha=0.3)
                        axes.scatter(
                            initial_design[0:1],
                            initial_design[1:2],
                            initial_design[2:3],
                            marker="x",
                            s=60,
                            c=NEUTRAL_COLOR,
                            depthshade=False,
                        )
                        axes.set_xlim(-4.0, 4.0)
                        axes.set_ylim(-4.0, 4.0)
                        axes.set_zlim(-4.0, 4.0)
                        axes.set_xlabel("$x_1$")
                        axes.set_ylabel("$x_2$")
                        axes.set_zlabel("$x_3$")
                        # One scale on the three axes keeps the spheres round.
                        axes.set_box_aspect((1.0, 1.0, 1.0), zoom=0.85)
                        row = comparisons[name]
                        purity_text = "-" if row.purity is None else f"{row.purity:.2f}"
                        useful_text = (
                            "-" if row.useful_fraction is None else f"{row.useful_fraction:.2f}"
                        )
                        axes.set_title(f"{name}: purity {purity_text}, useful {useful_text}")
                    # Surfaces and boxes of 3-D axes have no simple legend keys, so explicit
                    # keys stand for them.
                    figure.legend(
                        handles=[
                            Patch(
                                facecolor=to_rgba(GOOD_COLOR, 0.3),
                                edgecolor="none",
                                label="limit of good designs",
                            ),
                            Patch(
                                facecolor=to_rgba(ITEM_COLORS[3], 0.3),
                                edgecolor="none",
                                label="limit of physically feasible designs",
                            ),
                            Patch(
                                facecolor=to_rgba(ITEM_COLORS[0], 0.3),
                                edgecolor=ITEM_COLORS[0],
                                label="returned box",
                            ),
                            Line2D(
                                [],
                                [],
                                color=NEUTRAL_COLOR,
                                marker="x",
                                linestyle="none",
                                label="initial design",
                            ),
                        ],
                        loc="outside upper center",
                        ncols=2,
                        frameon=False,
                    )
                    if archive is not None and archive.path is not None:
                        save_figure(figure, archive.path / "requirement_space_boxes.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            label_records: dict[str, RunResultsValue] = {
                name: {"acceptable": acceptable.tolist(), "useful": useful.tolist()}
                for name, (acceptable, useful) in labels.items()
            }
            write_run_results(
                archive.path,
                run_name="tutorial_08_requirement_spaces",
                elapsed_seconds=elapsed,
                settings={
                    "seed": seed_record(rng),
                    "requirement_spaces": [rule.value for rule in rules],
                    "validation_samples": validation_samples,
                },
                results={
                    "labels": label_records,
                    "searches": {
                        name: {
                            "search": box_search_record(result),
                            "comparison": comparison_record(comparisons[name]),
                        }
                        for name, result in searches.items()
                    },
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return RequirementSpaceLesson(
        labels=labels,
        evaluator=evaluator,
        searches=searches,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 08, record it below RESULTS in the current folder, and show its figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the smaller settings of FAST_FIRST_RUN instead of the full lesson",
    )
    arguments = parser.parse_args()
    settings: _FastFirstRun = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the searches run.
    logging.basicConfig(level=logging.INFO)
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
