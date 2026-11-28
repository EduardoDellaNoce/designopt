# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search a constrained two-objective problem whose Pareto front and hypervolume are known.

Run from designoptpy with ``python examples/simple_examples/pareto_search_demo.py``.

Problem: minimize the squared distances to two points, ``f1 = x1^2 + x2^2`` and
``f2 = (x1 - 1)^2 + x2^2``, subject to ``0.25 - x1 <= 0`` (that is, ``x1 >= 0.25``) on the box
``-2 <= x1, x2 <= 2``. The search starts from an empty initial design, so the solver samples
its first population.

Theory and the worked reference:

1. A design dominates another when it is no worse in every objective and better in at least
   one. The Pareto front is the set of objective values of the feasible designs that no
   feasible design dominates.
2. Without the constraint, a design with ``x2 != 0`` is dominated by ``[x1, 0]``, which is
   closer to both points. So the front is ``x2 = 0`` with ``0 <= x1 <= 1``.
3. The inequality keeps ``0.25 <= x1 <= 1``. With ``t = x1``, the front is ``f1 = t^2``,
   ``f2 = (1 - t)^2``, so ``sqrt(f1) + sqrt(f2) = 1``. The tradeoff runs from
   ``[0.0625, 0.5625]`` at ``x1 = 0.25`` to ``[1, 0]`` at ``x1 = 1``.
4. The hypervolume is the area of objective space that the front dominates up to a reference
   point, here ``[1, 1]``. With ``u = f1``, the front is ``f2 = (1 - sqrt(u))^2`` for
   ``1/16 <= u <= 1``. The dominated area is the integral of
   ``1 - (1 - sqrt(u))^2 = 2 sqrt(u) - u`` from ``1/16`` to ``1``, that is,
   ``[4/3 u^(3/2) - u^2/2]`` from ``1/16`` to ``1`` ``= 5/6 - 29/1536 = 1251/1536``, about
   ``0.8145`` (:data:`EXACT_FRONT_HYPERVOLUME`). A finite archive covers less, so a target such
   as ``0.8`` can be reached and a target above ``1251/1536`` cannot.

:func:`pareto_search_demo` runs the Pareto search and checks its archive against this front
(:func:`check_front`): the largest ``|x2|`` of the archive designs, the largest
``|sqrt(f1) + sqrt(f2) - 1|``, and the archive hypervolume. The solver reports success for its
archive stall test (``"converged"``) and for a reached hypervolume target
(``"objective_threshold"``); the generation limit (``"max_iterations"``) is a normal stop for a
continuous front, so a nonempty archive is a useful completion.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, runs the
default search and two target experiments (``0.8``, which can be reached, and ``0.82``, which
cannot). It prints one archive line per search, the target lines, one sentence on the targets,
and the elapsed time. It records the console output in ``Console Output.txt`` and saves two
figures of the default search as Portable Network Graphics (PNG) files in a new
``RESULTS/pareto_search_demo/<timestamp>`` folder below the current folder: the archive view
``pareto_archive.png`` and the comparison with the analytical front ``front_check.png``. As its
last file, it writes ``Results.json``: the settings and the status, success signals, archive
size, and front checks of the three searches in one strict JSON file. Then it shows the
figures and waits until their windows close. ``results_folder=None``, or the
script option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, shows no
window.

Limits: the archive is a finite sample of a continuous front. Neither the stall test nor the
target proves a complete front. The draws of the search decide the archive, so another seed
gives another archive; the front checks hold for every seed. "Feasible" in this demo refers to
the constraint and the bounds of the optimization problem only.

Interactive path, from a Python session started in ``designoptpy``::

    import numpy as np
    from examples.simple_examples.pareto_search_demo import pareto_search_demo
    result = pareto_search_demo(max_iterations=200)   # more generations fill the gaps
    result.front
    np.sum(np.sqrt(result.pareto_objectives), axis=1)  # equals 1 on the front
    target = pareto_search_demo(hypervolume_target=0.8)
    [record.hypervolume for record in target.result.history]  # one value per generation
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    pareto_hypervolume,
    pareto_search,
)
from designoptpy.point.results import MultiobjectiveOptimizationResult

if TYPE_CHECKING:
    from matplotlib.figure import Figure

EXACT_FRONT_HYPERVOLUME: Final[float] = 1251.0 / 1536.0
"""Hypervolume of the constrained front up to ``[1, 1]``: ``1251/1536 = 0.814453125``."""

HYPERVOLUME_REFERENCE_POINT: Final[tuple[float, float]] = (1.0, 1.0)
"""Reference point of every hypervolume of this demo, in objective units."""


def distance_objectives(points: FloatArray) -> FloatArray:
    """Return the squared distances of each design to ``[0, 0]`` and to ``[1, 0]``.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Objective columns ``[x1^2 + x2^2, (x1 - 1)^2 + x2^2]``, shape (n_samples, 2), both
        nonnegative.
    """
    x1, x2 = points[:, 0], points[:, 1]
    return np.column_stack((x1**2 + x2**2, (x1 - 1.0) ** 2 + x2**2))


def x1_at_least_quarter(points: FloatArray) -> FloatArray:
    """Return the inequality residual ``0.25 - x1`` (feasible at or below zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals, shape (n_samples, 1).
    """
    return 0.25 - points[:, [0]]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FrontCheck(ImmutableArrayRecord):
    """Store the comparison of an archive with the analytical constrained front.

    Attributes
    ----------
    front_design_deviation : float | None
        Largest ``|x2|`` over the archive designs, ``>= 0``; zero on the front. None for an
        empty archive.
    front_residual : float | None
        Largest ``|sqrt(f1) + sqrt(f2) - 1|`` over the archive objectives, ``>= 0``; zero on the
        front. None for an empty archive.
    archive_hypervolume : float | None
        Hypervolume of the archive objectives up to :data:`HYPERVOLUME_REFERENCE_POINT`, at most
        :data:`EXACT_FRONT_HYPERVOLUME` for a feasible archive. None for an empty archive or
        when ``pareto_hypervolume`` reports it as unavailable.
    """

    front_design_deviation: float | None
    front_residual: float | None
    archive_hypervolume: float | None


def check_front(pareto_designs: ArrayLike, pareto_objectives: ArrayLike) -> FrontCheck:
    """Compare an archive with the analytical constrained front of the demo.

    Parameters
    ----------
    pareto_designs : array_like of shape (k, 2)
        Finite archive designs, one per row; ``k = 0`` is allowed.
    pareto_objectives : array_like of shape (k, 2)
        Finite, nonnegative archive objectives ``[f1, f2]`` aligned with the designs.

    Returns
    -------
    FrontCheck
        The largest ``|x2|``, the largest ``|sqrt(f1) + sqrt(f2) - 1|``, and the hypervolume up
        to ``[1, 1]``. All three are None for an empty archive.

    Raises
    ------
    ValueError
        If the arrays are not ``(k, 2)`` matrices with the same ``k``, an entry is not finite,
        or an objective is negative.

    Notes
    -----
    A design on the front has ``x2 = 0``, and its objectives satisfy
    ``sqrt(f1) + sqrt(f2) = 1``, so both deviations measure the distance of the archive from
    the analytical front. The objectives are squared distances, so their square roots are
    real.
    """
    designs = np.asarray(pareto_designs, dtype=np.float64)
    objectives = np.asarray(pareto_objectives, dtype=np.float64)
    if designs.size == 0 and objectives.size == 0:
        designs = designs.reshape(0, 2)
        objectives = objectives.reshape(0, 2)
    if (
        designs.ndim != 2
        or objectives.ndim != 2
        or designs.shape[1] != 2
        or objectives.shape[1] != 2
        or designs.shape[0] != objectives.shape[0]
    ):
        raise ValueError("pareto_designs and pareto_objectives must be (k, 2) with the same k.")
    if not (np.all(np.isfinite(designs)) and np.all(np.isfinite(objectives))):
        raise ValueError("pareto_designs and pareto_objectives must be finite.")
    if np.any(objectives < 0.0):
        raise ValueError("pareto_objectives must be nonnegative squared distances.")
    if designs.shape[0] == 0:
        return FrontCheck(
            front_design_deviation=None, front_residual=None, archive_hypervolume=None
        )
    return FrontCheck(
        front_design_deviation=float(np.max(np.abs(designs[:, 1]))),
        front_residual=float(np.max(np.abs(np.sum(np.sqrt(objectives), axis=1) - 1.0))),
        archive_hypervolume=pareto_hypervolume(objectives, np.array(HYPERVOLUME_REFERENCE_POINT)),
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParetoDemoResult(ImmutableArrayRecord):
    """Store one Pareto search of the demo and its front check.

    Attributes
    ----------
    pareto_designs : FloatArray
        Archive designs, shape ``(k, 2)``.
    pareto_objectives : FloatArray
        Archive objectives, shape ``(k, 2)``.
    front : FrontCheck
        Comparison of the archive with the analytical front.
    feasible : bool | None
        ``result.feasible``: True for a nonempty archive that passed the final check, False for
        an empty archive, None when the check was unavailable.
    solver_success : bool
        ``result.success``: the archive stall test or a reached hypervolume target, with a
        nonempty checked archive.
    useful_completion : bool
        True for a nonempty archive. The generation limit is a normal stop for a continuous
        front, so it does not prevent a useful completion.
    status : str
        ``OptimizationStatus`` value of the search: ``"converged"`` (archive stall),
        ``"objective_threshold"`` (reached target), or ``"max_iterations"``.
    final_hypervolume : float | None
        Hypervolume of the checked archive that the search computed for its target. None
        without a target, because the search then gets no reference point.
    result : MultiobjectiveOptimizationResult
        The solver result with its generation history, kept uncopied.
    """

    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    front: FrontCheck
    feasible: bool | None
    solver_success: bool
    useful_completion: bool
    status: str
    final_hypervolume: float | None
    result: MultiobjectiveOptimizationResult = field(metadata={"immutable": "opaque"})


def _number(value: float | None, specification: str) -> str:
    """Format an optional number, with ``unavailable`` for a missing value.

    Parameters
    ----------
    value : float or None
        Number to format.
    specification : str
        Format specification of the number.

    Returns
    -------
    str
        The formatted number, or ``"unavailable"`` for None.
    """
    return "unavailable" if value is None else format(value, specification)


def pareto_search_demo(
    *,
    max_iterations: int = 100,
    population_size: int = 40,
    hypervolume_target: float | None = None,
    rng: np.random.Generator | int | None = 1,
) -> ParetoDemoResult:
    """Run the Pareto search on the demo problem and check the archive against the front.

    Parameters
    ----------
    max_iterations : int, default=100
        Nonnegative generation limit.
    population_size : int, default=40
        Population size of at least two, the domain of the Pareto search. The solver default
        is 100; 40 keeps the demo short.
    hypervolume_target : float or None, default=None
        Positive, finite hypervolume target with the reference point ``[1, 1]``; the search
        stops when its checked archive reaches it. A target above
        :data:`EXACT_FRONT_HYPERVOLUME` cannot be reached, which is a valid lesson. None sets no
        target and no reference point.
    rng : numpy.random.Generator, int, or None, default=1
        Random generator, integer seed, or None for fresh entropy. An integer creates a new
        generator, so equal seeds give equal archives. NumPy's global random state is not
        changed.

    Returns
    -------
    ParetoDemoResult
        The archive, its front check, the success signals, and the solver result.

    Raises
    ------
    TypeError
        If a count is not an integer or ``hypervolume_target`` is not a real number.
    ValueError
        If a count is outside its domain or ``hypervolume_target`` is not positive and finite.

    Notes
    -----
    The function prints one archive line, and with a target one target line. It writes no file
    and draws no figure.
    """
    validate_integer(max_iterations, "max_iterations", minimum=0)
    validate_integer(population_size, "population_size", minimum=2)
    if hypervolume_target is not None:
        if isinstance(hypervolume_target, (bool, np.bool_)) or not isinstance(
            hypervolume_target, (int, float, np.integer, np.floating)
        ):
            raise TypeError("hypervolume_target must be a real number or None.")
        if not np.isfinite(hypervolume_target) or hypervolume_target <= 0.0:
            raise ValueError("hypervolume_target must be positive and finite.")
    options = ParetoSearchOptions(
        max_iterations=max_iterations,
        population_size=population_size,
        rng=rng,
        hypervolume_reference_point=(
            None if hypervolume_target is None else np.array(HYPERVOLUME_REFERENCE_POINT)
        ),
        hypervolume_target=None if hypervolume_target is None else float(hypervolume_target),
    )
    problem = OptimizationProblem.from_bounds(
        distance_objectives,
        np.empty((0, 2)),
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(inequality=x1_at_least_quarter),
        name="two distances with x1 >= 0.25",
    )
    result = pareto_search(problem, options=options)
    front = check_front(result.pareto_designs, result.pareto_objectives)
    archived = int(result.pareto_designs.shape[0])
    demo = ParetoDemoResult(
        pareto_designs=result.pareto_designs,
        pareto_objectives=result.pareto_objectives,
        front=front,
        feasible=result.feasible,
        solver_success=result.success,
        useful_completion=archived > 0,
        status=result.status.value,
        final_hypervolume=result.final_hypervolume,
        result=result,
    )
    print(
        f"Archive status {demo.status}; archived designs {archived}; largest |x2| "
        f"{_number(front.front_design_deviation, '.4g')}; largest front residual "
        f"{_number(front.front_residual, '.3g')}; archive hypervolume "
        f"{_number(front.archive_hypervolume, '.6f')} of the exact 1251/1536 = 0.814453",
        flush=True,
    )
    if hypervolume_target is not None:
        print(
            f"  target {hypervolume_target:g}: final hypervolume "
            f"{_number(demo.final_hypervolume, '.6f')}; success {demo.solver_success}",
            flush=True,
        )
    return demo


def plot_front_check(demo: ParetoDemoResult) -> Figure:
    """Draw the archive objectives against the analytical front of the demo.

    The function creates one pyplot figure in the figure style of the library views. It never
    shows or saves it. Wrap the call in ``matplotlib.pyplot.ioff()`` so that no window opens
    before the caller's show step.

    Parameters
    ----------
    demo : ParetoDemoResult
        Search whose archive objectives are drawn.

    Returns
    -------
    Figure
        One axes with ``f1`` and ``f2`` at equal scales: the archive as blue circles (identifier
        ``"archive"``), the analytical front ``f1 = t^2``, ``f2 = (1 - t)^2`` for
        ``0.25 <= t <= 1`` as a dark grey line above the archive (``"analytical-front"``), and
        the part ``0 <= t < 0.25`` that the constraint removes as a light grey dashed line
        (``"removed-front"``).

    Notes
    -----
    The front lines use 201 points; they evaluate no callback. The legend writes the
    comparison and the square roots as math text, because the text font has no ``>=`` glyph.
    A figure that fails to draw is closed before the error propagates.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import NEUTRAL_COLOR, PHASE_COLOR, figure_style, item_color

    with plt.rc_context(figure_style()):
        figure = plt.figure()
        try:
            axes = figure.subplots()
            front = np.linspace(0.25, 1.0, 201)
            removed = np.linspace(0.0, 0.25, 201)
            axes.plot(
                removed**2,
                (1.0 - removed) ** 2,
                color=PHASE_COLOR,
                linestyle="--",
                linewidth=1.5,
                label=r"removed by $x_{1} \geq 0.25$",
                gid="removed-front",
            )
            axes.plot(
                front**2,
                (1.0 - front) ** 2,
                color=NEUTRAL_COLOR,
                linewidth=1.5,
                label=r"analytical front, $\sqrt{f_{1}} + \sqrt{f_{2}} = 1$",
                gid="analytical-front",
                # Above the dense archive markers, so the front stays visible.
                zorder=3,
            )
            axes.plot(
                demo.pareto_objectives[:, 0],
                demo.pareto_objectives[:, 1],
                linestyle="none",
                marker="o",
                markersize=3,
                color=item_color(0),
                label="archive",
                gid="archive",
            )
            axes.set_xlabel("$f_{1}$")
            axes.set_ylabel("$f_{2}$")
            axes.set_title("Archive against the analytical front")
            axes.set_aspect("equal")
            axes.legend(loc="upper right")
            figure.set_label("Pareto archive against the analytical front")
        except BaseException:
            plt.close(figure)
            raise
    return figure


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParetoDemoResults(ImmutableArrayRecord):
    """Store the three searches of :func:`run`.

    Attributes
    ----------
    default : ParetoDemoResult
        Default search without a target.
    reachable_target : ParetoDemoResult
        Search with the target 0.8, below the exact hypervolume.
    unreachable_target : ParetoDemoResult
        Search with the target 0.82, above the exact hypervolume.
    elapsed_seconds : float
        Nonnegative wall-clock time of the three searches, in seconds. It depends on the
        computer and its load.
    """

    default: ParetoDemoResult
    reachable_target: ParetoDemoResult
    unreachable_target: ParetoDemoResult
    elapsed_seconds: float


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ParetoDemoResults:
    """Run the default Pareto search and the two target experiments, then draw two figures.

    The call runs :func:`pareto_search_demo` three times with the seed 1: with the defaults,
    with the target 0.8, and with the target 0.82. It prints a sentence on the targets and the
    elapsed time. It draws the archive view of the default search
    (``plot_point_multiobjective_optimization_results``) and :func:`plot_front_check`.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/pareto_search_demo/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``pareto_archive.png`` and ``front_check.png``. Its last
        file is ``Results.json``, with the settings and the signals and front checks of the
        three searches; the archive arrays stay in the returned record. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    ParetoDemoResults
        The three searches and the elapsed time.

    Notes
    -----
    Each search creates its own generator from the seed 1, so the three searches do not depend
    on their order. The views are shown only after the run folder closes, because the run folder
    copies the console output of the whole process while it is open. An error while the views
    are drawn or saved closes them.
    """
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("pareto_search_demo", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = time.perf_counter()
        default = pareto_search_demo()
        reachable = pareto_search_demo(hypervolume_target=0.8)
        unreachable = pareto_search_demo(hypervolume_target=0.82)
        print(
            "A target at most 1251/1536 can be reached; a larger target cannot, so that run "
            "ends by its generation limit or its stall test.",
            flush=True,
        )
        elapsed = time.perf_counter() - start
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        results = ParetoDemoResults(
            default=default,
            reachable_target=reachable,
            unreachable_target=unreachable,
            elapsed_seconds=elapsed,
        )
        # Without a run folder and without a request to show or keep them, the views are
        # not drawn.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import figure_style
            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.point.plotting import plot_point_multiobjective_optimization_results

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    view = plot_point_multiobjective_optimization_results(
                        default.result, objective_value_names=("$f_{1}$", "$f_{2}$")
                    )
                    figures.append(view.figure)
                    figures.append(plot_front_check(default))
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(view.figure, archive.path / "pareto_archive.png")
                        save_figure(figures[-1], archive.path / "front_check.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
        # The results file is the last result file of a saved run. The settings are the
        # fixed values of the three searches; the archive arrays stay in the returned record,
        # because each seed reproduces them.
        if archive is not None:
            assert archive.path is not None
            write_run_results(
                archive.path,
                run_name="pareto_search_demo",
                elapsed_seconds=elapsed,
                settings={
                    "seed": 1,
                    "max_iterations": 100,
                    "population_size": 40,
                    "hypervolume_reference_point": list(HYPERVOLUME_REFERENCE_POINT),
                    "hypervolume_targets": [0.8, 0.82],
                },
                results={
                    "exact_front_hypervolume": EXACT_FRONT_HYPERVOLUME,
                    **{
                        name: {
                            "status": demo.status,
                            "solver_success": demo.solver_success,
                            "useful_completion": demo.useful_completion,
                            "feasible": demo.feasible,
                            "archive_size": int(demo.pareto_designs.shape[0]),
                            "front_design_deviation": demo.front.front_design_deviation,
                            "front_residual": demo.front.front_residual,
                            "archive_hypervolume": demo.front.archive_hypervolume,
                            "final_hypervolume": demo.final_hypervolume,
                        }
                        for name, demo in (
                            ("default", default),
                            ("reachable_target", reachable),
                            ("unreachable_target", unreachable),
                        )
                    },
                },
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Search a constrained two-objective problem with a known Pareto front, record the "
            "run below RESULTS in the current folder, and show the archive figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
