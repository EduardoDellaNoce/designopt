# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 07: run a workbook of SSO option cases as one batch and compare them.

The problem. Each row of a case table is one case: one set of Solution Space Optimization
(SSO) options. Every case searches the radius-five ball around the origin (a design is good
when its distance ``d = |x|`` meets ``d <= 5``) for three variables in ``[-6, 6]``, from the
point ``[0, 0, 0]``, with the same evaluator and bounds. The distance is the system function
idea of tutorial 01. The packaged workbook ``data/batch_tutorial_sphere.xlsx`` holds six
cases: the reference case S001 and five cases that change one of its options (the sample
count, the growth rate, the consolidation purity, or the total iteration count). One fixed
option applies to every case: adaptive growth is off, so each case keeps its growth rate.

The batch runner ``batch_sso_stochastic_analysis`` runs every case from the same random
state. It returns the solution space, the postprocessed metrics, and the optimization record
of each case. The solution space type selects box SSO, or component SSO with the variable
groups ``[x1, x3]`` and ``x2``.

A call of :func:`run`, and also direct execution, prints the SSO progress records of every
case (in the script), one line per case with the settings that it ran and its result, and the
elapsed time. It records the console output in a new
``RESULTS/tutorial_07_batch_analysis/<timestamp>`` folder below the current folder, copies the
case table into it, and saves the figures below its ``batch_metrics`` folder: the comparison
and sensitivity figures of all cases and, by default with a run folder, the metric figures of
each case. It also writes ``Results.json``: the settings and, for each case, its executed
settings and its search record in one strict JSON file. Then it shows the comparison and
sensitivity figures. ``results_folder=None``, or
the script option ``--no-save``, writes no file. The case table can be a file in any format of
``read_batch_cases``: delimited text (``.csv``, ``.tsv``, ``.txt``, ``.dat``), an Excel
workbook (``.xlsx``, ``.xlsm``, ``.xltx``, ``.xltm``), or an OpenDocument workbook
(``.ods``); ``.xls`` and ``.xlsb`` must be saved as ``.xlsx`` first.

Theory, in four parts:

1. Cases and fixed options. A case states only the options that it changes; the fixed
   options and the library defaults fill the rest. A ``reference_id`` names the case that a
   case is compared with. Every case starts from the same random-generator state, so two
   cases draw the same numbers as long as they make the same decisions (common random
   numbers). Their differences then come from their options, not from sampling luck.
2. Caps. ``maximum_iterations`` caps each stochastic phase of every case, and
   ``sample_count`` scales the sample settings of all cases by one common factor, so their
   ratios are kept before the integer rounding. With both caps, each case may evaluate at most
   ``2 * sample_count * maximum_iterations`` designs. Uncapped, S001 (40 iterations in
   total) runs up to 20 + 20 iterations and S006 (20) up to 10 + 10. A cap can change a case
   or make two cases equal: with ``maximum_iterations=3``, S001 and S006 both run 3 + 3
   iterations. The runner then warns (``CaseLimitsWarning``), and the executed options of each
   case state what it ran.
3. Figures. The comparison figures show every case over its evaluations. The sensitivity
   figures show the effect of each option that a case changes alone, read from the executed
   options: cases that ran alike show no effect, although their declared options differ. The
   case figures repeat the metric figures of a single run for every case. A saved run is a
   record, so it keeps every case figure on disk by default; they are saved and closed at
   once. A run without a run folder skips them by default.
4. Component mode. Component SSO grows one region per variable group and trims them
   together, so it costs more than box SSO. Start it with small caps, such as 3 iterations
   and 50 samples.

Limits: the changes across cases show the sensitivity of this problem to the options, but
random variation also affects each outcome. A bounded comparison does not establish settings
that are best for every problem, and one run per case gives no replicate evidence; tutorial 10
repeats cases with several seeds. The same seed repeats every result.

Measured with the default call (seed 4, box mode, no caps) on one development computer: all
six cases ended with ``consolidation-complete`` after 8000, 4000, 12000, 8000, 8000, and 4000
evaluations, with the final box measures 220.6 (S001), 246 (S002), 225.5 (S003), 231.5
(S004), 305.7 (S005), and 247.8 (S006). Only S005, whose consolidation stops at the purity
0.85, ended with a last sample purity below 1 (0.98), and its box is the largest. Every
final volume exceeds the volume 192.45 of the largest cube in the ball (tutorial 04), so every
box holds bad designs, also where the last sample purity is 1. A saved
default run draws 61 figures (9 per case and 7 summary figures). The figures take most of
its time: on a loaded computer the batch took 34 s without figures and 179 s with them.

Interactive path (from a Python session started in ``designoptpy``)::

    from examples.tutorials.tutorial_07_batch_analysis import run
    from designoptpy.sso import BatchCase

    result = run(results_folder=None)
    [case.id for case in result.cases]
    result.executed_options[0]
    run(results_folder=None, case_figures=True)
    run(solution_space_type="component", maximum_iterations=3, sample_count=50)
    cases = result.cases
    extension = (
        BatchCase("S007", "S001", {**cases[0].options, "growth_rate": 0.3}),
        BatchCase("S008", "S001", {**cases[0].options, "maximum_iterations": 60}),
    )
    run(cases=(*cases, *extension))  # uncapped, S008 runs up to 30 + 30 iterations
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BatchCase,
    BatchCaseLimits,
    BatchSsoResult,
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    MappingEvaluator,
    read_batch_cases,
)
from designoptpy.sso.batch import batch_sso_stochastic_analysis

if TYPE_CHECKING or __package__:
    from ._lesson_records import box_search_record, component_search_record, seed_record
else:
    from _lesson_records import box_search_record, component_search_record, seed_record

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: The packaged case table of the lesson: six box SSO cases around the reference S001.
WORKBOOK: Final[Path] = Path(__file__).resolve().parent / "data" / "batch_tutorial_sphere.xlsx"
#: Lower bounds of the three design variables.
DESIGN_LOWER: Final = np.full(3, -6.0)
#: Upper bounds of the three design variables.
DESIGN_UPPER: Final = np.full(3, 6.0)
#: Largest good distance from the origin: the radius of the ball.
UPPER_LIMIT: Final = 5.0
#: Starting design of every case.
INITIAL_DESIGN: Final = np.zeros(3)
#: Variable groups of component mode: ``[x1, x3]`` and ``x2`` (zero-based indices).
COMPONENT_GROUPS: Final = (np.array([0, 2]), np.array([1]))
#: Options that apply to every case. Adaptive growth off keeps each case's growth rate.
FIXED_OPTIONS: Final[Mapping[str, object]] = {"adaptive_growth": False}


def distance_from_center(designs: FloatArray) -> FloatArray:
    """Return the distance of each design from the origin, the system function of the lesson.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 3)
        Finite real designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        Euclidean norms ``|x|``, nonnegative. One column: the single performance measure.
    """
    return np.linalg.norm(designs, axis=1, keepdims=True)


@dataclass(frozen=True, slots=True, eq=False)
class BatchLessonResult(ImmutableArrayRecord):
    """Store the declared cases, the batch result, the executed options, and the run settings.

    Attributes
    ----------
    cases : tuple of BatchCase
        Declared cases, in batch order.
    batch : BatchSsoResult
        Solution spaces, metrics, and optimization results of every case, in batch order.
    executed_options : tuple of BoxSsoOptions or ComponentSsoOptions
        Options that each case ran with: the fixed and case options after the caps,
        ``optimization_results[i].options``. With a limits record, which the lesson always
        passes, they state explicit phase schedules and phase iteration limits.
    case_table : pathlib.Path or None
        The case table file, or None for supplied cases.
    case_figures : bool
        Whether the metric figures of each case were requested (resolved from None).
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, through the figure saving.
    """

    cases: tuple[BatchCase, ...]
    batch: BatchSsoResult
    executed_options: tuple[BoxSsoOptions | ComponentSsoOptions, ...]
    case_table: Path | None
    case_figures: bool
    elapsed_seconds: float


def _samples_text(options: BoxSsoOptions | ComponentSsoOptions) -> str:
    """Return the executed sample setting of a case as printed text.

    Parameters
    ----------
    options : BoxSsoOptions or ComponentSsoOptions
        Effective options of a run (``result.effective_options``), with both phase
        schedules stated.

    Returns
    -------
    str
        The common sample setting of both phases, for example ``"200"``, or
        ``"<exploration> / <consolidation>"`` when the phases differ.
    """
    exploration, consolidation = options.exploration_samples, options.consolidation_samples
    if exploration == consolidation:
        return str(exploration)
    return f"{exploration} / {consolidation}"


def _print_case_line(
    case: BatchCase,
    metrics: BoxRunMetrics,
    result: BoxOptimizationResult | ComponentOptimizationResult,
) -> None:
    """Print the settings that one case ran and its result in one line.

    Parameters
    ----------
    case : BatchCase
        Declared case.
    metrics : BoxRunMetrics
        Postprocessed metrics of the case (``ComponentRunMetrics`` in component mode).
    result : BoxOptimizationResult or ComponentOptimizationResult
        Optimization result of the case.

    Returns
    -------
    None
        The function prints one line.

    Notes
    -----
    The sample setting and the phase iteration limits come from ``result.effective_options``,
    the options that the run executed. The final measure and the last sample purity come
    from the metrics, and the evaluation count from ``result.operation_summary``, which counts
    the evaluated rows also without a retained history. A missing value, or an empty purity
    series of a run that evaluated no batch, prints ``unavailable``; a count of 0 evaluated
    rows is a measured count and prints 0. Adaptive growth is off, so the growth rate is not
    clipped.
    """
    effective = cast("BoxSsoOptions | ComponentSsoOptions | None", result.effective_options)
    if effective is None:
        settings = "executed settings unavailable"
    else:
        settings = (
            f"{_samples_text(effective)} samples, {effective.maximum_exploration_iterations} + "
            f"{effective.maximum_consolidation_iterations} iterations, growth rate "
            f"{effective.growth_rate:g}"
        )
    final_measure = (
        "unavailable" if metrics.final_measure is None else f"{metrics.final_measure:.4g}"
    )
    last_purity = f"{metrics.purity[-1]:.3f}" if metrics.purity.size else "unavailable"
    summary = result.operation_summary
    evaluations = "unavailable" if summary is None else str(summary.total_evaluations)
    print(
        f"{case.id} (reference {case.reference_id or '-'}): {settings}; final measure "
        f"{final_measure}, last sample purity {last_purity}, {evaluations} evaluations, "
        f"{result.termination_reason.value}",
        flush=True,
    )


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    cases: Sequence[BatchCase] | str | Path | None = None,
    solution_space_type: Literal["box", "component"] = "box",
    maximum_iterations: int | None = None,
    sample_count: int | None = None,
    case_figures: bool | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BatchLessonResult:
    """Run every case of a case table as one SSO batch, print what each ran, and draw them.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Random generator, integer seed, or None for fresh entropy. It is converted once with
        ``numpy.random.default_rng``, and every case starts from a full copy of it, so the
        cases share their start state. A supplied generator does not advance.
    cases : sequence of BatchCase, str, pathlib.Path, or None, default=None
        The cases: None reads the packaged workbook :data:`WORKBOOK`; a path reads that case
        table with ``read_batch_cases`` (any of its formats); a sequence supplies the cases
        directly.
    solution_space_type : {"box", "component"}, default="box"
        Box SSO, or component SSO with the variable groups ``[x1, x3]`` and ``x2``. Exact
        names only.
    maximum_iterations : int or None, default=None
        Positive cap on each phase iteration limit of every case. None sets no cap.
    sample_count : int or None, default=None
        Positive cap on the largest phase sample count; it scales the sample settings of
        all cases by one common factor. None sets no cap. With both caps, each case may
        evaluate at most ``2 * sample_count * maximum_iterations`` designs.
    case_figures : bool or None, default=None
        Also draw the metric figures of every case. None means True with a run folder and
        False without one. With a run folder, the case figures are saved below
        ``batch_metrics/<case ID>`` and closed at once; without one, they follow
        ``show_figures`` and ``keep_figures``.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_07_batch_analysis/<timestamp>``. A relative path starts
        at the current folder. The run folder holds ``Console Output.txt``, a copy of the
        console output, a copy of the case table file, the figures as Portable Network
        Graphics (PNG) files below ``batch_metrics``, and ``Results.json``, the settings and
        the executed settings and search record of each case. None writes no file. Source
        files are never copied.
    show_figures : bool, default=True
        Show the comparison and sensitivity figures in windows after the run folder closes.
        Without ``keep_figures``, the call waits until the user closes the windows, and then
        closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the windows open and the call returns without waiting.
        Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    BatchLessonResult
        The declared cases, the batch result, the executed options, the case table, the
        resolved case-figure flag, and the elapsed time.

    Raises
    ------
    ValueError
        If ``solution_space_type`` is not one of its names, if a cap is below one, or if the
        case table cannot be read.
    TypeError
        If a cap is not an integer, ``case_figures`` is not a Boolean or None, or a supplied
        case is not a ``BatchCase``.

    Warns
    -----
    CaseLimitsWarning
        When the caps change the executed settings of a case, or make two cases execute
        equal settings.

    Notes
    -----
    The inputs are checked and the case table is read before the run folder is created, so
    an invalid input or an unreadable table writes no file. With ``results_folder=None`` and
    both figure options false, no figure is drawn and Matplotlib is not imported. Figures
    that fail to draw or save are closed before the error propagates.
    """
    # Read the cases first, so an unreadable table creates no run folder. A str is also a
    # Sequence, so the path types are tested first.
    case_table: Path | None
    if cases is None:
        case_table = WORKBOOK
        declared = read_batch_cases(case_table)
    elif isinstance(cases, (str, Path)):
        case_table = Path(cases)
        declared = read_batch_cases(case_table)
    else:
        case_table = None
        declared = tuple(cases)
        if not all(isinstance(case, BatchCase) for case in declared):
            raise TypeError("cases must hold BatchCase records")
    if solution_space_type not in ("box", "component"):
        raise ValueError("solution_space_type must be 'box' or 'component'")
    if maximum_iterations is not None:
        maximum_iterations = validate_integer(maximum_iterations, "maximum_iterations", minimum=1)
    if sample_count is not None:
        sample_count = validate_integer(sample_count, "sample_count", minimum=1)
    if case_figures is not None and not isinstance(case_figures, bool):
        raise TypeError("case_figures must be a bool or None")
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_07_batch_analysis", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = time.perf_counter()
        # Step 1: a saved run keeps its input table. A saved run is a record, so it also keeps
        # the case figures by default.
        if archive is not None and case_table is not None:
            assert archive.path is not None
            shutil.copy2(case_table, archive.path / case_table.name)
        draw_case_figures = archive is not None if case_figures is None else case_figures

        # Step 2: one evaluator for every case; component mode groups the variables.
        evaluator = MappingEvaluator(distance_from_center, performance_upper=UPPER_LIMIT)
        layout = (
            ComponentLayout(COMPONENT_GROUPS, dimension=3)
            if solution_space_type == "component"
            else None
        )

        # Step 3: the caps. With both caps, the evaluation cap covers both phases.
        limits = BatchCaseLimits(
            sample_count=sample_count,
            maximum_iterations=maximum_iterations,
            maximum_function_evaluations=(
                2 * sample_count * maximum_iterations
                if sample_count is not None and maximum_iterations is not None
                else None
            ),
        )

        # Step 4: run every case from a copy of the same generator. CaseLimitsWarning
        # messages reach the console through the warnings module.
        batch = batch_sso_stochastic_analysis(
            declared,
            evaluator,
            INITIAL_DESIGN,
            DESIGN_LOWER,
            DESIGN_UPPER,
            component_layout=layout,
            fixed_options=FIXED_OPTIONS,
            rng=generator,
            case_limits=limits,
        )
        results = batch.optimization_results
        # The runner passes the executed options of each case to the optimizer.
        executed_options = tuple(
            cast("BoxSsoOptions | ComponentSsoOptions", result.options) for result in results
        )

        # Step 5: one line per case with the settings that it ran and its result.
        for case, metrics, result in zip(batch.cases, batch.metrics, results, strict=True):
            _print_case_line(case, metrics, result)

        # Step 6: the figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.sso.batch_plotting import (
                plot_batch_box_metrics,
                plot_batch_component_metrics,
            )

            batch_folder = (
                None
                if archive is None or archive.path is None
                else (archive.path / "batch_metrics")
            )

            def draw(families: tuple[str, ...], close_after_saving: bool) -> tuple[Figure, ...]:
                """Draw the selected figure families with the plotter of the search type.

                Parameters
                ----------
                families : tuple of str
                    Figure families of the batch plotters.
                close_after_saving : bool
                    Close the per-case figures after they are saved.

                Returns
                -------
                tuple of Figure
                    The figures that the plotter returns.

                Notes
                -----
                Both plotters read the executed options, so the sensitivity figures show
                only the effects of settings that ran. Component mode uses the raw measures
                (no box normalization).
                """
                if solution_space_type == "component":
                    return plot_batch_component_metrics(
                        batch.cases,
                        cast("tuple[ComponentOptimizationResult, ...]", results),
                        plot_families=families,
                        executed_options=cast("tuple[ComponentSsoOptions, ...]", executed_options),
                        save_folder=batch_folder,
                        close_after_saving=close_after_saving,
                    )
                return plot_batch_box_metrics(
                    batch.cases,
                    cast("tuple[BoxOptimizationResult, ...]", results),
                    plot_families=families,
                    executed_options=cast("tuple[BoxSsoOptions, ...]", executed_options),
                    save_folder=batch_folder,
                    close_after_saving=close_after_saving,
                )

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    if draw_case_figures:
                        # With a run folder the case figures are saved and closed at once;
                        # without one they follow show_figures and keep_figures.
                        case_views = draw(("individual",), close_after_saving=True)
                        if archive is None:
                            figures.extend(case_views)
                    # The comparison and sensitivity figures are unmanaged figures.
                    # plt.figure(view) registers each one with pyplot, so plt.show() can
                    # display it.
                    for view in draw(("comparison", "sensitivity"), close_after_saving=False):
                        figures.append(plt.figure(view))
                except BaseException:
                    # Figures that fail to draw or save do not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed_seconds = time.perf_counter() - start
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        # Step 7: the results file of a saved run. A case table is named by its file name,
        # never by its path. Each case holds the settings that it executed.
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="tutorial_07_batch_analysis",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "seed": seed_record(rng),
                    "case_table": None if case_table is None else case_table.name,
                    "solution_space_type": solution_space_type,
                    "maximum_iterations": maximum_iterations,
                    "sample_count": sample_count,
                    "case_figures": draw_case_figures,
                    "fixed_options": FIXED_OPTIONS,
                },
                results={
                    "cases": [
                        {
                            "id": case.id,
                            "reference_id": case.reference_id or None,
                            "number_samples": executed.number_samples,
                            "maximum_exploration_iterations": (
                                executed.maximum_exploration_iterations
                            ),
                            "maximum_consolidation_iterations": (
                                executed.maximum_consolidation_iterations
                            ),
                            "growth_rate": executed.growth_rate,
                            "search": (
                                component_search_record(result)
                                if isinstance(result, ComponentOptimizationResult)
                                else box_search_record(result)
                            ),
                        }
                        for case, executed, result in zip(
                            batch.cases, executed_options, results, strict=True
                        )
                    ]
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return BatchLessonResult(
        cases=batch.cases,
        batch=batch,
        executed_options=executed_options,
        case_table=case_table,
        case_figures=draw_case_figures,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 07, record it below RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure files"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records of every SSO iteration of every case while the batch runs.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
