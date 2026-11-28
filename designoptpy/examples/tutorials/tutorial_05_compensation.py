# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 05: compare a compensation box with a full-design box inside a sphere.

A design ``[x1, x2, x3]`` is good when its distance from the origin is at most 5. A full-design
box search treats every variable as an early decision: the box fixes a range for each of
``x1``, ``x2``, and ``x3``, and every combination must be good. Compensation splits the
variables. The A-space holds the early decisions ``[x1, x2]``; the B-space holds the late
decision ``x3``, which is chosen again for each A-space design. An A-space design is good when
some ``x3`` in ``[-6, 6]`` makes the full design good. Such an ``x3`` is a witness.

The lesson evaluates three A-space designs, searches a full-design box and a compensation box
with the same options, compares both with their analytic references, and draws them in one
figure. Adaptive ``x3`` choices permit a wider A-space box than the projection of the
full-design box.

The default call runs the full lesson; most of the run goes to the witness searches.
:data:`FAST_FIRST_RUN` holds smaller settings for a first run::

    from examples.tutorials.tutorial_05_compensation import FAST_FIRST_RUN, run

    run(**FAST_FIRST_RUN)

``python tutorial_05_compensation.py --fast-first-run`` runs them from the command line.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict

import numpy as np

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    CompensationEvaluationMetadata,
    CompensationEvaluator,
    MappingEvaluator,
    estimate_solution_space_purity,
    optimize_box,
)

if TYPE_CHECKING or __package__:
    from ._lesson_records import (
        ReferenceComparison,
        bounds_record,
        box_search_record,
        comparison_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )
else:
    from _lesson_records import (
        ReferenceComparison,
        bounds_record,
        box_search_record,
        comparison_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Variables of the A-space (early decisions): ``x1`` and ``x2``. ``x3`` is the B-space.
A_SPACE_MASK: Final = np.array([True, True, False])
#: Radius of the ball of good designs.
SPHERE_RADIUS: Final = 5.0
#: Half-width of the largest centered cube inside the sphere, ``5 / sqrt(3)``.
CUBE_HALF_WIDTH: Final = SPHERE_RADIUS / math.sqrt(3.0)
#: Half-width of the largest centered square inside the A-space disk, ``5 / sqrt(2)``.
SQUARE_HALF_WIDTH: Final = SPHERE_RADIUS / math.sqrt(2.0)
#: A-space designs of the evaluator demonstration.
DEMONSTRATION_DESIGNS: Final = np.array([[0.0, 0.0], [3.0, 3.0], [4.5, 4.5]])
#: Seed of the independent validation generator.
VALIDATION_SEED: Final = 29


def distance_from_origin(designs: FloatArray) -> FloatArray:
    """Return the Euclidean distance of each full design from the origin.

    Parameters
    ----------
    designs : FloatArray
        Finite real design matrix of shape (n_samples, 3), one full design per row.

    Returns
    -------
    FloatArray
        Distances as an (n_samples, 1) raw-performance matrix.

    Notes
    -----
    With the upper limit 5, ``MappingEvaluator`` divides by the limit magnitude, so the
    deficit is ``(distance - 5) / 5``.
    """
    return np.linalg.norm(designs, axis=1, keepdims=True)


def lesson_options(*, number_samples: int = 100, maximum_iterations: int = 20) -> BoxSsoOptions:
    """Return the box search settings that both searches of the lesson use.

    Parameters
    ----------
    number_samples : int, default=100
        Positive number of designs per iteration.
    maximum_iterations : int, default=20
        Positive iteration limit of each phase, exploration and consolidation.

    Returns
    -------
    BoxSsoOptions
        ``number_samples`` per iteration, ``maximum_iterations`` in each phase with fixed
        iteration counts, and the candidate boxes before and after trimming saved for the
        ``IntervalBounds`` convergence view.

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
        save_candidate_box_before_trim=True,
        save_candidate_box_after_trim=True,
    )


class _FastFirstRun(TypedDict, total=False):
    """Keywords of :func:`run` for a fast first run.

    Attributes
    ----------
    options : BoxSsoOptions
        Search settings of both searches.
    """

    options: BoxSsoOptions


#: Smaller settings for a fast first run: 5 iterations per phase instead of 20. Less search
#: work can give smaller or less pure boxes.
FAST_FIRST_RUN: Final[_FastFirstRun] = {"options": lesson_options(maximum_iterations=5)}


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CompensationLesson(ImmutableArrayRecord):
    """Results of the compensation lesson.

    Attributes
    ----------
    evaluator : CompensationEvaluator
        Compensation evaluator of the sphere: A-space ``[x1, x2]``, B-space ``x3``.
    demonstration : DesignEvaluation
        Evaluation of the three A-space designs ``[0, 0]``, ``[3, 3]``, and ``[4.5, 4.5]``.
        Its metadata is a ``CompensationEvaluationMetadata`` with the selected ``x3`` of
        each row.
    full_design : BoxOptimizationResult
        Box search over ``[x1, x2, x3]``.
    compensation : BoxOptimizationResult
        Box search over the A-space ``[x1, x2]`` with the compensation evaluator.
    full_design_reference : Box
        Largest cube inside the sphere, half-width ``5 / sqrt(3)``.
    compensation_reference : Box
        Largest square inside the A-space disk of radius 5, half-width ``5 / sqrt(2)``.
    comparisons : tuple[ReferenceComparison, ReferenceComparison]
        Comparison rows of the full-design box and of the compensation box, in this order.
    """

    evaluator: CompensationEvaluator
    demonstration: DesignEvaluation
    full_design: BoxOptimizationResult
    compensation: BoxOptimizationResult
    full_design_reference: Box
    compensation_reference: Box
    comparisons: tuple[ReferenceComparison, ReferenceComparison]


def run(
    *,
    options: BoxSsoOptions | None = None,
    maximum_optimizations: int | None = None,
    maximum_closest_evaluated: int | None = None,
    witness_maximum_iterations: int | None = None,
    rng: np.random.Generator | int | None = 7,
    validation_samples: int = 10_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CompensationLesson:
    """Compare a compensation box in the A-space with a full-design box in the sphere.

    The lesson works in these steps and prints each result.

    1. Evaluator demonstration: the compensation evaluator evaluates the A-space designs
       ``[0, 0]``, ``[3, 3]``, and ``[4.5, 4.5]``. For each, it prints the selected ``x3``,
       the deficit, and whether a witness was found, then the analytic check
       ``x1**2 + x2**2 <= 25``.
    2. Full-design search: a box search over ``[x1, x2, x3]`` from ``[3, 0, 0]`` in
       ``[-6, 6] ** 3``.
    3. Compensation search: a box search over the A-space ``[x1, x2]`` from ``[3, 0]`` in
       ``[-6, 6] ** 2`` with the compensation evaluator. The lesson prints one summary line
       per search: the stopping reason, the iterations, the evaluated designs, and the box.
    4. Comparison: the volume of each box beside its analytic reference (the largest cube for
       the full-design box, the largest square for the compensation box), their ratio, and
       the sampled purity of new uniform designs in each box.
    5. Figure ``a_space_boxes.png``: both boxes and both references in the ``(x1, x2)``
       plane, the disk of A-space designs with a witness, and the initial design.

    Last, the function prints the elapsed time and, with a run folder, writes
    ``Results.json``.

    Parameters
    ----------
    options : BoxSsoOptions, optional
        Search settings of both searches. Omitted uses :func:`lesson_options`: 100 samples
        and 20 iterations in each phase.
    maximum_optimizations : int or None, default=None
        Nonnegative cap on the witness solver starts of each A-space design. ``None`` allows
        every start. Zero evaluates the starts without solving.
    maximum_closest_evaluated : int or None, default=None
        Nonnegative number of nearby earlier witnesses that serve as starts. ``None`` uses
        every earlier witness of the same evaluation call; zero uses none.
    witness_maximum_iterations : int or None, default=None
        Positive iteration limit of each witness search (SciPy SLSQP ``maxiter``). ``None``
        keeps the SciPy default.
    rng : numpy.random.Generator, int, or None, default=7
        Start of the search generators: a Generator, an integer seed, or None for fresh
        entropy. The function converts it once with ``numpy.random.default_rng`` and gives each
        search a full copy of that start (``designoptpy.core.sampling.copy_generator``). Both
        searches therefore start from the same state, and a supplied generator does not
        advance. A generator whose seed source is a user-defined ``ISeedSequence`` cannot be
        copied and raises ``TypeError``. NumPy's global random state stays unchanged.
    validation_samples : int, default=10000
        Positive number of uniform validation designs in each box.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_05_compensation/<timestamp>``. A relative path starts at
        the current folder. The run folder holds ``Console Output.txt``, a copy of the
        console output, the figure ``a_space_boxes.png``, a Portable Network Graphics (PNG)
        file, and ``Results.json``, the settings and numbers of the run. None writes no file.
        Source files are never copied.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the window opens and the call returns without waiting.
        Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    CompensationLesson
        The evaluator, the demonstration evaluation, both search results, both analytic
        references, and both comparison rows.

    Raises
    ------
    TypeError
        If a count is not an integer (a Boolean is not a count), or the evaluator returns
        metadata of another type.
    ValueError
        If ``maximum_optimizations`` or ``maximum_closest_evaluated`` is negative, or
        ``witness_maximum_iterations`` or ``validation_samples`` is below one. These checks
        run before the run folder is created.
    RuntimeError
        If the compensation evaluator exposes no A-space bounds or initial design, or a
        validation returns no estimate. Full-design bounds and a positive
        ``validation_samples`` always give them, so this signals a library defect.

    Notes
    -----
    A full-design box lets every variable vary independently: each ``x3`` of the box must
    work with each ``[x1, x2]``. Compensation holds an A-space design fixed and searches the
    B-space for a witness, a value of ``x3`` that makes the full design good. The A-space
    design is good when the witness search finds one. A failed finite search is
    inconclusive: it does not prove that no witness exists.

    For this sphere, ``x3 = 0`` minimizes the distance for every fixed ``[x1, x2]``, so the
    A-space designs with a witness fill the disk ``x1**2 + x2**2 <= 25``. The largest centered
    square in that disk has ``2 * h**2 = 25``, so ``h = 5 / sqrt(2)`` and the area is 50. The
    full-design reference is the largest cube in the ball: its farthest corner is at
    ``sqrt(3) * a = 5``, so ``a = 5 / sqrt(3)``. Its projection onto ``(x1, x2)`` is a square
    of half-width 2.8868, narrower than 3.5355. Adaptive ``x3`` choices therefore permit a
    wider A-space box.

    Witness search starts come from the closest earlier witnesses in the A-space, then the
    B-space part of the initial design (``x3 = 0``), then the B-space center (``x3 = 0``);
    identical starts are removed. Every witness of this sphere has ``x3 = 0``, so each search
    has one start, and ``maximum_optimizations`` and ``maximum_closest_evaluated`` do not
    change the boxes here. On other problems, smaller witness limits reduce work and can
    miss witnesses, which can shrink the compensation box. Each witness search keeps the
    witnesses of one evaluation call only (``append_new_closest=False``).

    Ratio and purity: without physical feasibility requirements the acceptable designs are
    the good designs, so a ratio above one proves that a box holds bad designs. The full-design
    box is validated directly. The A-space box is validated with the exact witness: ``[x1, x2]``
    has a witness exactly when ``[x1, x2, 0]`` is good, so the check needs no witness search.
    The validation designs come from one separate generator with the seed 29, first for the
    full-design box and then for the A-space box.

    The fast first run uses 5 iterations per phase; the smaller search can return smaller or
    less pure boxes. With ``results_folder=None`` and both figure options false, no figure is
    drawn. A figure that fails to draw or save is closed before the error propagates.
    """
    started = time.perf_counter()
    if maximum_optimizations is not None:
        maximum_optimizations = validate_integer(
            maximum_optimizations, "maximum_optimizations", minimum=0
        )
    if maximum_closest_evaluated is not None:
        maximum_closest_evaluated = validate_integer(
            maximum_closest_evaluated, "maximum_closest_evaluated", minimum=0
        )
    if witness_maximum_iterations is not None:
        witness_maximum_iterations = validate_integer(
            witness_maximum_iterations, "witness_maximum_iterations", minimum=1
        )
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    options = lesson_options() if options is None else options
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_05_compensation", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = np.random.default_rng(rng)
        base_evaluator = MappingEvaluator(distance_from_origin, performance_upper=SPHERE_RADIUS)
        design_space = Box(np.full(3, -6.0), np.full(3, 6.0))
        initial_design = np.array([3.0, 0.0, 0.0])
        # A full-design initial design and full-design bounds give the evaluator the A-space
        # part of the initial design and the A-space bounds.
        evaluator = CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=A_SPACE_MASK,
            design_space_lower=design_space.lower,
            design_space_upper=design_space.upper,
            b_space_initial_design=initial_design,
            maximum_optimizations=maximum_optimizations,
            maximum_closest_evaluated=maximum_closest_evaluated,
            optimizer_options=(
                {}
                if witness_maximum_iterations is None
                else {"minimize_options": {"maxiter": witness_maximum_iterations}}
            ),
            save_b_space_optimal=True,
        )

        # Step 1: evaluate three A-space designs; the evaluator searches x3 for each.
        print("Step 1: compensation evaluator, A-space [x1, x2], B-space x3", flush=True)
        demonstration = evaluator.evaluate(DEMONSTRATION_DESIGNS)
        metadata = demonstration.metadata
        if not isinstance(metadata, CompensationEvaluationMetadata):
            raise TypeError("compensation evaluator returned unexpected metadata")
        deficits = demonstration.performance_deficit[:, 0]
        # A row has a witness exactly when its returned full design is good.
        witness_found = deficits <= 0.0
        selected_x3: list[float | None] = []
        for design, sample, deficit, found in zip(
            DEMONSTRATION_DESIGNS, metadata.samples, deficits, witness_found, strict=True
        ):
            optimal = sample.b_space_optimal
            x3 = None if optimal is None else float(np.asarray(optimal).reshape(-1)[0])
            selected_x3.append(x3)
            print(
                f"  A-space design [{design[0]:g}, {design[1]:g}]: selected x3 "
                f"{'unavailable' if x3 is None else f'{x3:.4f}'}, deficit {deficit:+.4f}, "
                f"{'witness found' if found else 'no witness found (inconclusive search)'}",
                flush=True,
            )
        squared = ", ".join(f"{value:g}" for value in np.sum(DEMONSTRATION_DESIGNS**2, axis=1))
        print(
            f"Analytic check: x1^2 + x2^2 = {squared}; a witness exists exactly when this is "
            "at most 25.",
            flush=True,
        )

        # Steps 2 and 3: both searches start from copies of one start state.
        print(flush=True)
        print("Step 2: full-design box search over [x1, x2, x3]", flush=True)
        full_design = optimize_box(
            base_evaluator,
            initial_design,
            design_space,
            options=options,
            rng=copy_generator(start),
        )
        _print_search("Full-design search", full_design)
        print("Step 3: compensation box search over the A-space [x1, x2]", flush=True)
        a_initial = evaluator.a_space_initial_design
        a_lower, a_upper = evaluator.a_space_lower_bound, evaluator.a_space_upper_bound
        if a_initial is None or a_lower is None or a_upper is None:
            raise RuntimeError("the compensation evaluator must expose its A-space bounds")
        compensation = optimize_box(
            evaluator,
            a_initial,
            Box(a_lower, a_upper),
            options=options,
            rng=copy_generator(start),
        )
        _print_search("Compensation search", compensation)
        print("Adaptive x3 choices permit a wider A-space box.", flush=True)

        # Step 4: analytic references and independent validation.
        full_design_reference = Box(np.full(3, -CUBE_HALF_WIDTH), np.full(3, CUBE_HALF_WIDTH))
        compensation_reference = Box(np.full(2, -SQUARE_HALF_WIDTH), np.full(2, SQUARE_HALF_WIDTH))
        validation = np.random.default_rng(VALIDATION_SEED)
        full_box = full_design.candidate_box
        full_estimate = estimate_solution_space_purity(
            base_evaluator, full_box, full_box, validation_samples, rng=validation
        )

        def exact_witness(a_space_designs: FloatArray) -> DesignEvaluation:
            """Evaluate A-space designs with their exact witness ``x3 = 0``.

            Parameters
            ----------
            a_space_designs : FloatArray
                A-space designs of shape (n_samples, 2).

            Returns
            -------
            DesignEvaluation
                Deficits of the full designs ``[x1, x2, 0]``. ``x3 = 0`` minimizes the
                distance, so a design is good exactly when it has a witness.
            """
            full = np.column_stack((a_space_designs, np.zeros(len(a_space_designs))))
            return base_evaluator.evaluate(full)

        a_box = compensation.candidate_box
        a_estimate = estimate_solution_space_purity(
            exact_witness, a_box, a_box, validation_samples, rng=validation
        )
        if full_estimate is None or a_estimate is None:
            raise RuntimeError("the validation drew no design")
        comparisons = (
            reference_comparison(
                "Full-design box",
                volume=float(np.prod(full_box.upper - full_box.lower)),
                reference_volume=(2.0 * CUBE_HALF_WIDTH) ** 3,
                labels=full_estimate.labels,
                validation_sample_count=full_estimate.draw_count,
            ),
            reference_comparison(
                "Compensation box (A-space)",
                volume=float(np.prod(a_box.upper - a_box.lower)),
                # The exact area 2 * 5**2. The product of the widths of the constructed
                # square, (2 * 5/sqrt(2))**2, rounds to 49.99999999999999.
                reference_volume=2.0 * SPHERE_RADIUS**2,
                labels=a_estimate.labels,
                validation_sample_count=a_estimate.draw_count,
            ),
        )
        print_reference_comparisons(comparisons)

        # Step 5: the figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.geometry import plot_circle_2d
            from designoptpy.core.plotting.style import (
                ITEM_COLORS,
                NEUTRAL_COLOR,
                figure_size,
                figure_style,
            )
            from designoptpy.sso.plotting import plot_box

            # plt.ioff() keeps interactive mode from displaying the figure before the show
            # step; figure_style() gives the figure the font, sizes, and layout of the library.
            with plt.ioff(), plt.rc_context(figure_style()):
                # 7.2 inches give the two-column legend (about 6.6 inches) a margin on both sides.
                figure = plt.figure(figsize=figure_size("square"))
                figures.append(figure)
                try:
                    axes = figure.subplots()
                    # Blue: the compensation box and its reference; purple: the full-design
                    # box and its reference. Dashed outlines are analytic references.
                    plot_box(axes, a_box, color=ITEM_COLORS[0], label="computed compensation box")
                    plot_box(
                        axes,
                        compensation_reference,
                        color=ITEM_COLORS[0],
                        linestyle="--",
                        label="largest square in the A-space disk",
                    )
                    plot_box(
                        axes,
                        full_box,
                        color=ITEM_COLORS[3],
                        dimensions=(0, 1),
                        label="computed full-design box, projected",
                    )
                    plot_box(
                        axes,
                        full_design_reference,
                        color=ITEM_COLORS[3],
                        dimensions=(0, 1),
                        linestyle="--",
                        label="largest cube in the sphere, projected",
                    )
                    # The outline shows where the analytic square comes from.
                    plot_circle_2d(
                        axes,
                        (0.0, 0.0),
                        SPHERE_RADIUS,
                        fill=False,
                        linestyle=":",
                        edgecolor=NEUTRAL_COLOR,
                        label="A-space designs with a witness (radius 5)",
                    )
                    axes.scatter(
                        a_initial[0:1],
                        a_initial[1:2],
                        marker="x",
                        s=60,
                        c=NEUTRAL_COLOR,
                        label="initial design",
                    )
                    axes.set_xlim(-6.0, 6.0)
                    axes.set_ylim(-6.0, 6.0)
                    axes.set_aspect("equal")
                    axes.set_xlabel("$x_1$ (A-space)")
                    axes.set_ylabel("$x_2$ (A-space)")
                    axes.set_title(
                        "Radius-5 sphere: A-space boxes\n"
                        "full-design boxes projected onto $x_1$ and $x_2$; "
                        "dashed: analytic references"
                    )
                    figure.legend(loc="outside upper center", ncols=2, frameon=False)
                    if archive is not None and archive.path is not None:
                        save_figure(figure, archive.path / "a_space_boxes.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    plt.close(figure)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="tutorial_05_compensation",
                elapsed_seconds=elapsed,
                settings={
                    "seed": seed_record(rng),
                    "maximum_optimizations": maximum_optimizations,
                    "maximum_closest_evaluated": maximum_closest_evaluated,
                    "witness_maximum_iterations": witness_maximum_iterations,
                    "validation_samples": validation_samples,
                },
                results={
                    "evaluator_demonstration": {
                        "a_space_designs": DEMONSTRATION_DESIGNS,
                        "selected_b_space": [[value] for value in selected_x3],
                        "performance_deficit": deficits,
                        "witness_found": witness_found,
                    },
                    "full_design": {
                        "search": box_search_record(full_design),
                        "reference_box": bounds_record(full_design_reference),
                        "comparison": comparison_record(comparisons[0]),
                    },
                    "compensation": {
                        "search": box_search_record(compensation),
                        "reference_box": bounds_record(compensation_reference),
                        "comparison": comparison_record(comparisons[1]),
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
    return CompensationLesson(
        evaluator=evaluator,
        demonstration=demonstration,
        full_design=full_design,
        compensation=compensation,
        full_design_reference=full_design_reference,
        compensation_reference=compensation_reference,
        comparisons=comparisons,
    )


def _print_search(name: str, result: BoxOptimizationResult) -> None:
    """Print one summary line of a box search and its returned box.

    Parameters
    ----------
    name : str
        Label of the search.
    result : BoxOptimizationResult
        Completed box search.

    Returns
    -------
    None
        The function prints the stopping reason, the iterations, the evaluated designs, and
        the box bounds.
    """
    record = box_search_record(result)
    bounds = ", ".join(
        f"[{lower:.3f}, {upper:.3f}]"
        for lower, upper in zip(result.candidate_box.lower, result.candidate_box.upper, strict=True)
    )
    print(
        f"{name}: {result.termination_reason.value}, {record['iterations']} iterations, "
        f"{record['evaluated_rows']} evaluated designs, box {bounds}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 05, record it below RESULTS in the current folder, and show its figure."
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
