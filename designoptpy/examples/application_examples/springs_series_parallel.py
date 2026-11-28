# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare planar trimming and corner removal on six springs in series and in parallel.

Problem. Six linear springs form two branches of three springs each. The springs of one
branch act in series, and the two branches act in parallel. The design variables are the six
stiffnesses ``k1`` to ``k6``, each in ``[1, 30]`` (any consistent stiffness unit, for example
N/mm). :func:`series_parallel_stiffness` returns the total stiffness of the network::

    k_total = 1 / (1/k1 + 1/k2 + 1/k3) + 1 / (1/k4 + 1/k5 + 1/k6)

A good design meets the one performance requirement ``3 <= k_total <= 5``. The model has no
physical feasibility requirement, so every good design is also valid.

Method. Each branch is one component: component Solution Space Optimization (SSO) searches one
three-dimensional region per branch, and the Cartesian product of the two regions is the
component solution space. Every combination of one design from each region should be good, so
each branch can be designed on its own. The boundaries of the good designs are curved:
``1/k_a + 1/k_b + 1/k_c`` is constant on them. The same search runs twice, once with planar
trimming (regions cut by planes) and once with corner removal (regions that lose axis-aligned
corners). Both runs start from copies of one random generator and differ only in the region
type, so the reader can compare how the two geometries fit the curved boundaries.

Settings. Both runs start from the good design ``k = 5`` everywhere (total ``10/3``) and run a
fixed number of iterations: 300 samples per iteration, 50 exploration and 50 consolidation
iterations, growth rate 0.1 with adaptation, at least 1000 padding rows, no leanness, advanced
shape samples, ``reduced`` trimming passes, and the score order ascending then descending
(:func:`spring_study_options`).

Output. :func:`run` prints, for each run, the region type, the elapsed time, the termination
reason, the two final component measures, and the number of evaluated designs. Library
progress records appear through :mod:`logging`; direct execution displays them. It shows one
3D figure per component with both regions, and the comparison views of the two runs. With
``evolution_iterations``, it also shows the evolution of the corner-removal regions. It prints
the elapsed time last.

By default, :func:`run` records a new ``RESULTS/springs_series_parallel/<timestamp>`` run
folder below the current folder. It holds ``Console Output.txt``; the component figures
``component_solution_space_1`` and ``component_solution_space_2`` in PNG and PDF; the metric
figure set of each run in ``planar_trimming`` and ``corner_removal`` (PNG and PDF, saved and
closed at once, not shown); the comparison views in ``comparison`` (PNG and PDF); the
evolution views in ``evolution`` (PNG); and ``Results.json``, the settings and the summary of
each run. Direct execution calls :func:`run` with this default. To write no file, call
``run(results_folder=None)`` or run the script with ``--no-save``; ``--no-show`` opens no
figure window.

Run time. The default 50 + 50 iterations of 300 samples is a long run (many minutes):
planar trimming dominates, and its iteration time grows with the number of cuts. The default
evolution figure adds several more minutes for its four iterations. :data:`FAST_FIRST_RUN`
holds smaller settings for a first run::

    from examples.application_examples.springs_series_parallel import FAST_FIRST_RUN, run

    run(**FAST_FIRST_RUN)

``python springs_series_parallel.py --fast-first-run`` runs them from the command line. To see
the evolution of the corner-removal regions at the end of exploration and at the start of
consolidation of the default run, call ``run(evolution_iterations=(47, 48, 49, 50))``.
Smaller settings reduce work and can change solution quality.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_samples
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    LeannessPolicy,
    MappingEvaluator,
    PlanarRegion,
    ShapeType,
    TrimmingOrderMode,
    TrimmingPasses,
    optimize_components,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Spring indices of each branch, zero-based: the springs of one branch act in series, and the
#: branches act in parallel. Each branch is one component of the study.
SPRING_BRANCHES: Final[tuple[tuple[int, ...], ...]] = ((0, 1, 2), (3, 4, 5))
#: Name of the one performance column of :func:`series_parallel_stiffness`.
SPRING_PERFORMANCE_NAMES: Final[tuple[str, ...]] = ("total_stiffness",)
#: Lower and upper limit of the total stiffness of a good design.
STIFFNESS_LIMITS: Final[tuple[float, float]] = (3.0, 5.0)
#: Lower and upper bound of each spring stiffness in the design space.
_STIFFNESS_BOUNDS: Final[tuple[float, float]] = (1.0, 30.0)
#: Stiffness of every spring in the initial design, a good design with total ``10/3``.
_INITIAL_STIFFNESS: Final[float] = 5.0
#: Display names of the six stiffnesses, one-based as in the library figures.
_STIFFNESS_NAMES: Final[tuple[str, ...]] = tuple(f"$k_{{{index}}}$" for index in range(1, 7))


class SpringStudySettings(TypedDict):
    """Keywords of :func:`run` for a fast first run.

    Attributes
    ----------
    number_samples : int
        Samples per iteration.
    maximum_exploration_iterations, maximum_consolidation_iterations : int
        Fixed iteration counts of the two phases.
    """

    number_samples: int
    maximum_exploration_iterations: int
    maximum_consolidation_iterations: int


#: Smaller settings for a fast first run: 100 samples and 5 + 5 iterations instead of 300 and
#: 50 + 50. The two searches then take seconds instead of many minutes (about 5 to 7 s in
#: measurements on a lightly loaded computer), and drawing and saving the figures takes longer
#: than the searches. The smaller search can return smaller or less pure regions.
FAST_FIRST_RUN: Final[SpringStudySettings] = {
    "number_samples": 100,
    "maximum_exploration_iterations": 5,
    "maximum_consolidation_iterations": 5,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class SpringStudyResult:
    """Store the two component searches of the spring study.

    Attributes
    ----------
    planar_trimming : ComponentOptimizationResult
        Search with planar trimming regions.
    corner_removal : ComponentOptimizationResult
        Search with corner-removal regions.
    elapsed_seconds : tuple[float, float]
        Wall-clock time of each search in seconds, planar trimming first.
    """

    planar_trimming: ComponentOptimizationResult
    corner_removal: ComponentOptimizationResult
    elapsed_seconds: tuple[float, float]


def series_parallel_stiffness(
    stiffnesses: ArrayLike, branches: Sequence[Sequence[int]]
) -> FloatArray:
    """Return the total stiffness of springs in series within branches and branches in parallel.

    Parameters
    ----------
    stiffnesses : array_like of shape (n_samples, n_springs)
        Finite positive spring stiffnesses, one design per row, in any consistent stiffness
        unit. An empty ``(0, n_springs)`` batch is allowed.
    branches : sequence of sequences of int
        Zero-based spring columns of each branch; NumPy integer arrays are accepted too. The
        branches partition the columns: each column appears in exactly one branch, and every
        branch is nonempty. Booleans are not indices.

    Returns
    -------
    FloatArray
        Total stiffness of shape (n_samples, 1), in the unit of ``stiffnesses``:
        ``sum over branches b of 1 / sum_{i in b} (1/k_i)``, summed in branch order.

    Raises
    ------
    ValueError
        If ``stiffnesses`` is not a finite real matrix or holds a value at or below zero, or
        if ``branches`` is not a partition of the spring columns.

    Notes
    -----
    Springs in series carry the same force, so their compliances (displacements per unit
    force, ``1/k``) add, and the branch stiffness is the inverse of the summed compliance.
    Branches in parallel share one displacement, so their stiffnesses add. The model assumes
    linear springs with positive stiffness: a zero stiffness would divide by zero, and a
    negative spring is not physical. A spring in no branch, or in two branches, is not a
    series-parallel network of the given springs.

    Examples
    --------
    >>> series_parallel_stiffness([[2.0, 2.0, 3.0]], [[0, 1], [2]])
    array([[4.]])
    """
    springs = as_samples(stiffnesses, name="stiffnesses")
    if np.any(springs <= 0.0):
        raise ValueError("stiffnesses must be positive")
    groups = _branch_columns(branches, springs.shape[1])
    total = sum(
        (1.0 / np.sum(1.0 / springs[:, group], axis=1) for group in groups),
        start=np.zeros(springs.shape[0]),
    )
    return np.asarray(total, dtype=np.float64).reshape(-1, 1)


def _branch_columns(branches: object, column_count: int) -> list[list[int]]:
    """Validate that the branches partition the spring columns.

    Parameters
    ----------
    branches : object
        Candidate sequence (or array) of nonempty sequences (or arrays) of zero-based integer
        column indices.
    column_count : int
        Number of spring columns.

    Returns
    -------
    list[list[int]]
        The column indices of each branch as built-in integers, in the given order.

    Raises
    ------
    ValueError
        If ``branches`` is not a nonempty sequence of nonempty sequences of integers (Booleans
        are not integers), or if the indices do not use every column exactly once.
    """
    message = "branches must partition the spring columns: each index once, none missing"
    containers = (Sequence, np.ndarray)
    if (
        isinstance(branches, (str, bytes))
        or not isinstance(branches, containers)
        or not len(branches)
    ):
        raise ValueError(message)
    groups: list[list[int]] = []
    for branch in branches:
        if (
            isinstance(branch, (str, bytes))
            or not isinstance(branch, containers)
            or not len(branch)
        ):
            raise ValueError(message)
        if any(
            isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
            for index in branch
        ):
            raise ValueError(message)
        groups.append([int(index) for index in branch])
    if sorted(index for group in groups for index in group) != list(range(column_count)):
        raise ValueError(message)
    return groups


def spring_study_options(
    *,
    number_samples: int = 300,
    maximum_exploration_iterations: int = 50,
    maximum_consolidation_iterations: int = 50,
    keep_evolution: bool = False,
) -> ComponentSsoOptions:
    """Return the shared component search settings of both runs, without a region factory.

    Every setting of the study is set explicitly, also where it equals the current default,
    so the study keeps its settings if a default changes. Every other field keeps its
    default: the requirement space, the purity thresholds, the growth bounds, the candidate
    sampler (individually feasible component samples), and uniform padding. :func:`run` adds
    the factory of each run with ``dataclasses.replace``: ``candidate_factories=PlanarRegion``
    and ``candidate_factories=CornerRemovalRegion``. Their defaults are the study settings: a
    normalized growth direction, trimming with normalized variables, and, for corner removal,
    the trimming slack 0.5.

    Parameters
    ----------
    number_samples : int, default=300
        Positive number of samples per iteration in both phases.
    maximum_exploration_iterations, maximum_consolidation_iterations : int, default=50
        Positive iteration counts of the two phases. Both counts are fixed: no convergence
        test stops a phase early.
    keep_evolution : bool, default=False
        Keep the candidate regions before and after trimming, the evaluated samples, and their
        acceptability labels of every iteration, for the evolution figure. Retention draws no
        random number, so it does not change the search.

    Returns
    -------
    ComponentSsoOptions
        Fixed iteration counts, at least 1000 padding rows used in trimming, growth rate 0.1
        with adaptation, leanness never, earlier evaluated rows not reused in consolidation,
        shape samples in both phases (not useful, advanced shape type), ``reduced`` trimming
        passes, and the score order ascending then descending.

    Raises
    ------
    TypeError
        If a count is not an integer or ``keep_evolution`` is not a bool.
    ValueError
        If a count is below one.
    """
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    maximum_exploration_iterations = validate_integer(
        maximum_exploration_iterations, "maximum_exploration_iterations", minimum=1
    )
    maximum_consolidation_iterations = validate_integer(
        maximum_consolidation_iterations, "maximum_consolidation_iterations", minimum=1
    )
    if not isinstance(keep_evolution, bool):
        raise TypeError("keep_evolution must be a bool")
    return ComponentSsoOptions(
        number_samples=number_samples,
        maximum_exploration_iterations=maximum_exploration_iterations,
        maximum_consolidation_iterations=maximum_consolidation_iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        minimum_padding=1000,
        growth_rate=0.1,
        adaptive_growth=True,
        apply_leanness=LeannessPolicy.NEVER,
        use_padding=True,
        reuse_previous_samples=False,
        use_shape_samples_exploration=True,
        use_shape_samples_consolidation=True,
        shape_samples_useful_exploration=False,
        shape_samples_useful_consolidation=False,
        shape_type=ShapeType.ADVANCED,
        trimming_passes=TrimmingPasses.REDUCED,
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        save_candidate_regions_before_trim=keep_evolution,
        save_candidate_regions_after_trim=keep_evolution,
        save_evaluated_samples=keep_evolution,
        save_is_acceptable=keep_evolution,
    )


def _evolution_iterations(value: Sequence[int] | None, total: int) -> tuple[int, ...] | None:
    """Validate the iteration indices of the evolution figure.

    Parameters
    ----------
    value : Sequence[int] or None
        Candidate zero-based iteration indices, or ``None`` for no evolution figure.
    total : int
        Number of iterations of the run, exploration plus consolidation.

    Returns
    -------
    tuple[int, ...] or None
        The indices as built-in integers, in the given order, or ``None``.

    Raises
    ------
    TypeError
        If ``value`` is not a sequence or an entry is not an integer.
    ValueError
        If ``value`` is empty, an entry lies outside ``[0, total)``, or an entry repeats.
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("evolution_iterations must be a sequence of integers or None")
    indices = tuple(validate_integer(index, "evolution_iterations", minimum=0) for index in value)
    if not indices or len(set(indices)) != len(indices) or max(indices) >= total:
        raise ValueError(
            f"evolution_iterations must hold distinct iteration indices in [0, {total})"
        )
    return indices


def _check_bool(value: object, name: str) -> bool:
    """Return a Boolean switch unchanged.

    Parameters
    ----------
    value : object
        Candidate switch.
    name : str
        Argument name used in the error message.

    Returns
    -------
    bool
        The value itself.

    Raises
    ------
    TypeError
        If the value is not a Python Boolean.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _measure_list(result: ComponentOptimizationResult) -> list[float] | None:
    """Return the final component measures as floats, or ``None`` when unavailable.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Search result.

    Returns
    -------
    list[float] or None
        One measure per component in layout order, or ``None`` when the result holds none.
    """
    measures = result.final_component_measure
    return None if measures is None else [float(value) for value in measures]


def run(
    *,
    number_samples: int = 300,
    maximum_exploration_iterations: int = 50,
    maximum_consolidation_iterations: int = 50,
    evolution_iterations: Sequence[int] | None = None,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SpringStudyResult:
    """Search the two spring branches with planar trimming and with corner removal.

    The function builds the evaluator of the requirement ``3 <= k_total <= 5``, the design
    space ``[1, 30]**6``, and the layout of :data:`SPRING_BRANCHES`. It runs
    :func:`~designoptpy.sso.optimize_components` from ``k = 5`` everywhere, first with
    planar trimming and then with corner removal, each with a full copy of the same generator.
    For each run it prints the region type, the elapsed time, the termination reason, the two
    final component measures, and the number of evaluated designs. Then it draws the figures
    (when the call saves, shows, or keeps them) and prints the elapsed time.

    Figures:

    1. One 3D figure per component (``component_solution_space_1`` and ``_2``) with the
       planar trimming region (item color 0) and the corner-removal region (item color 1),
       drawn with the grid step 0.02 of each plotted interval. Tradeoff: about 1.3e5 grid
       nodes per region instead of about 1.0e6 at the default step 0.01, so a slightly
       coarser surface. The PDF file holds the region surfaces as an image of 200 dots per
       inch and the axes, texts, and legend as vectors, because about 1e5 vector triangles
       per surface make a file of about 2 MB that takes several times longer to write.
       Shown.
    2. The metric figure set of each run (``planar_trimming`` and ``corner_removal``), only
       with a run folder: saved and closed at once, not shown.
    3. The comparison views of the two runs (``comparison``): shown with the summary figures.
    4. With ``evolution_iterations``: the evolution of both corner-removal regions in a series
       layout (``evolution``), with the grid step 0.02 and the same tradeoff. Shown.

    Parameters
    ----------
    number_samples : int, default=300
        Positive number of samples per iteration in both phases.
    maximum_exploration_iterations, maximum_consolidation_iterations : int, default=50
        Positive, fixed iteration counts of the two phases.
    evolution_iterations : Sequence[int] or None, default=None
        Distinct zero-based iteration indices in ``[0, maximum_exploration_iterations +
        maximum_consolidation_iterations)`` of the evolution figure of the corner-removal run,
        or ``None`` for no evolution figure. When figures are drawn, both runs then keep the
        regions and the samples of every iteration; this changes no result. With the default
        counts, ``(47, 48, 49, 50)`` are the last three exploration iterations and the first
        consolidation iteration. These four iterations take several minutes to draw.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the shared generator, converted by ``numpy.random.default_rng`` before the
        run folder is created. Each run receives a full copy
        (``designoptpy.core.sampling.copy_generator``), so both runs start from the same
        random state, and a supplied generator does not advance. NumPy's global random state
        stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/springs_series_parallel/<timestamp>``. A relative path starts at the
        current folder. The run folder holds ``Console Output.txt``, the figures listed above
        (the component, metric, and comparison figures in PNG and PDF, the evolution figures
        in PNG), and ``Results.json``: the settings, and for each run its elapsed time,
        termination reason, final component measures, evaluated designs, and iterations. None
        writes no file.
    show_figures : bool, default=True
        Show the component, comparison, and evolution figures in windows after the run folder
        closes. Without ``keep_figures``, the call waits until the user closes the windows,
        and then closes the figures.
    keep_figures : bool, default=False
        Leave the shown figures open in pyplot after the call returns, for further
        interaction. With ``show_figures``, the windows open and the call returns without
        waiting.

    Returns
    -------
    SpringStudyResult
        The two search results and their elapsed times.

    Raises
    ------
    TypeError
        If a count or an evolution index is not an integer, ``evolution_iterations`` is not a
        sequence, ``rng`` is not a generator source, or ``show_figures`` or ``keep_figures``
        is not a bool.
    ValueError
        If a count is below one or ``evolution_iterations`` is empty, repeats an index, or
        holds an index outside the iterations of the run. These checks run before the run
        folder is created.

    Notes
    -----
    Planar trimming cuts a region with planes through its samples, so it can follow a curved
    boundary with many cuts; each cut adds work to later iterations. Corner removal removes
    axis-aligned corners, which suits boundaries that bound each stiffness from below: a
    branch is too soft when one of its springs is too soft. Both regions come from finite
    samples, so a region does not prove that every design in it is good.

    The settings differ from a run without figures only in the retention of the evolution
    data, which draws no random number. A figure that fails to draw or save is closed before
    the error propagates.

    Examples
    --------
    A fast first run::

        from examples.application_examples.springs_series_parallel import FAST_FIRST_RUN, run

        study = run(**FAST_FIRST_RUN)
        study.corner_removal.final_component_measure
    """
    started = time.perf_counter()
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    maximum_exploration_iterations = validate_integer(
        maximum_exploration_iterations, "maximum_exploration_iterations", minimum=1
    )
    maximum_consolidation_iterations = validate_integer(
        maximum_consolidation_iterations, "maximum_consolidation_iterations", minimum=1
    )
    evolution = _evolution_iterations(
        evolution_iterations, maximum_exploration_iterations + maximum_consolidation_iterations
    )
    generator = np.random.default_rng(rng)
    _check_bool(show_figures, "show_figures")
    _check_bool(keep_figures, "keep_figures")
    seed = rng if isinstance(rng, int) and not isinstance(rng, bool) else None
    draw_figures = results_folder is not None or show_figures or keep_figures
    options = spring_study_options(
        number_samples=number_samples,
        maximum_exploration_iterations=maximum_exploration_iterations,
        maximum_consolidation_iterations=maximum_consolidation_iterations,
        keep_evolution=evolution is not None and draw_figures,
    )
    # The two runs differ only in the region type.
    planar_options = replace(options, candidate_factories=PlanarRegion)
    corner_options = replace(options, candidate_factories=CornerRemovalRegion)

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("springs_series_parallel", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        folder = None if archive is None else archive.path
        evaluator = MappingEvaluator(
            partial(series_parallel_stiffness, branches=SPRING_BRANCHES),
            performance_lower=STIFFNESS_LIMITS[0],
            performance_upper=STIFFNESS_LIMITS[1],
        )
        design_space = Box(np.full(6, _STIFFNESS_BOUNDS[0]), np.full(6, _STIFFNESS_BOUNDS[1]))
        layout = ComponentLayout(tuple(np.array(branch) for branch in SPRING_BRANCHES), dimension=6)
        initial_design = np.full(6, _INITIAL_STIFFNESS)

        # Common random numbers: each run receives a full copy of the same generator.
        results: list[ComponentOptimizationResult] = []
        seconds: list[float] = []
        method_records: list[dict[str, object]] = []
        for method, label, method_options in (
            ("planar", "Planar trimming", planar_options),
            ("corner", "Corner removal", corner_options),
        ):
            search_started = time.perf_counter()
            result = optimize_components(
                evaluator,
                initial_design,
                design_space,
                layout,
                options=method_options,
                rng=copy_generator(generator),
            )
            elapsed_search = time.perf_counter() - search_started
            measures = _measure_list(result)
            evaluated = sum(record.number_evaluated_samples for record in result.iterations)
            measure_text = (
                "unavailable" if measures is None else ", ".join(f"{m:.6g}" for m in measures)
            )
            print(
                f"{label}: {elapsed_search:.1f} s, {result.termination_reason.value}, "
                f"component measures {measure_text}, {evaluated} evaluated designs",
                flush=True,
            )
            results.append(result)
            seconds.append(elapsed_search)
            method_records.append(
                {
                    "method": method,
                    "elapsed_seconds": elapsed_search,
                    "termination_reason": result.termination_reason.value,
                    "final_component_measure": measures,
                    "evaluated_designs": evaluated,
                    "iterations": len(result.iterations),
                }
            )
        planar_result, corner_result = results

        if draw_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.artist import Artist
            from matplotlib.patches import Patch

            from designoptpy.core.plotting import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style, item_color
            from designoptpy.sso.batch_plotting import plot_sso_comparison_box_component_metrics
            from designoptpy.sso.plotting import (
                plot_component_evolution,
                plot_component_metrics,
                plot_region,
            )

            labels = ("Planar trimming", "Corner removal")
            # plt.ioff() keeps interactive mode from displaying a figure before the show step;
            # figure_style() gives the figures the font, sizes, and layout of the library.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    # 1. One 3D figure per component with both regions.
                    for component, branch in enumerate(SPRING_BRANCHES):
                        figure = plt.figure(figsize=figure_size("square"))
                        figures.append(figure)
                        axes = figure.add_subplot(projection="3d")
                        # At most five ticks per axis keep the tick labels of the square view apart.
                        axes.locator_params(nbins=4)
                        axes.set_proj_type("persp")
                        # Matplotlib leaves the labels of 3-D axes out of the layout; a
                        # smaller box keeps them inside the square figure.
                        axes.set_box_aspect((1, 1, 1), zoom=0.85)
                        for index, result in enumerate(results):
                            surface = plot_region(
                                axes,
                                cast(CandidateRegion, result.candidate_regions[component]),
                                step_size=0.02,
                                facecolor=item_color(index),
                                alpha=0.25,
                            )
                            # The PDF holds the surface of about 1e5 triangles as an image;
                            # as vectors it takes several times longer to write and is ~2 MB.
                            cast(Artist, surface).set_rasterized(True)
                        axes.set_xlim(*_STIFFNESS_BOUNDS)
                        axes.set_ylim(*_STIFFNESS_BOUNDS)
                        axes.set_zlim(*_STIFFNESS_BOUNDS)
                        axes.set_xlabel(_STIFFNESS_NAMES[branch[0]])
                        axes.set_ylabel(_STIFFNESS_NAMES[branch[1]])
                        axes.set_zlabel(_STIFFNESS_NAMES[branch[2]])
                        axes.set_title(f"Component {component + 1}")
                        axes.legend(
                            handles=[
                                Patch(facecolor=item_color(index), alpha=0.25, label=label)
                                for index, label in enumerate(labels)
                            ],
                            loc="upper left",
                        )
                        if folder is not None:
                            save_figure(
                                figure,
                                folder / f"component_solution_space_{component + 1}",
                                formats=("png", "pdf"),
                            )

                    # 2. The metric figure set of each run: case figures, saved and closed.
                    if folder is not None:
                        for result, subfolder in zip(
                            results, ("planar_trimming", "corner_removal"), strict=True
                        ):
                            plot_component_metrics(
                                result,
                                save_folder=folder / subfolder,
                                close_after_saving=True,
                                save_options={"formats": ("png", "pdf")},
                            )

                    # 3. The comparison views: unmanaged figures, registered with pyplot so
                    # that they can be shown with the summary figures.
                    for view in plot_sso_comparison_box_component_metrics(
                        (),
                        (planar_result, corner_result),
                        component_labels=labels,
                        save_folder=None if folder is None else folder / "comparison",
                        save_options={"formats": ("png", "pdf")},
                    ):
                        figures.append(plt.figure(view))

                    # 4. The evolution of the corner-removal regions.
                    if evolution is not None:
                        figures.extend(
                            plot_component_evolution(
                                corner_result,
                                iteration_indices=evolution,
                                layout="series",
                                variable_names=_STIFFNESS_NAMES,
                                step_size=0.02,
                                save_folder=None if folder is None else folder / "evolution",
                                save_options={"formats": ("png",)},
                            )
                        )
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if folder is not None:
            write_run_results(
                folder,
                run_name="springs_series_parallel",
                elapsed_seconds=elapsed,
                settings={
                    "number_samples": number_samples,
                    "maximum_exploration_iterations": maximum_exploration_iterations,
                    "maximum_consolidation_iterations": maximum_consolidation_iterations,
                    "evolution_iterations": None if evolution is None else list(evolution),
                    "seed": seed,
                    "branches": [list(branch) for branch in SPRING_BRANCHES],
                    "stiffness_limits": list(STIFFNESS_LIMITS),
                    "design_space": {
                        "lower": design_space.lower,
                        "upper": design_space.upper,
                    },
                    "initial_design": initial_design,
                },
                results={"methods": method_records},
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for created in figures:
                plt.close(created)
    return SpringStudyResult(
        planar_trimming=planar_result,
        corner_removal=corner_result,
        elapsed_seconds=(seconds[0], seconds[1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare planar trimming and corner removal on six springs, record the run below "
            "RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the smaller settings of FAST_FIRST_RUN instead of the full study",
    )
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the searches run.
    logging.basicConfig(level=logging.INFO)
    results_folder = None if arguments.no_save else "RESULTS"
    if arguments.fast_first_run:
        run(**FAST_FIRST_RUN, results_folder=results_folder, show_figures=not arguments.no_show)
    else:
        run(results_folder=results_folder, show_figures=not arguments.no_show)
