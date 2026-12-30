# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare four gradient searches in the curved Rosenbrock valley from one bounded start.

Run from ``designoptpy``::

    python examples/optimization_algorithms/comparisons/point_gradient_search.py

Problem: minimize the Rosenbrock function ``f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2`` on the box
``[0, 1.5]^2`` from ``[0.1, 0.5]``. The analytical minimum is ``[1, 1]`` with ``f = 0``.

Methods, in the order of the run:

- Steepest descent moves along the negative gradient, the direction of the fastest local
  decrease, and selects the step length with a line search.
- The conjugate gradient method adds a multiple of the previous direction to the negative
  gradient. The conjugacy coefficient sets the multiple; the default Fletcher-Reeves coefficient
  is ``|g_k|^2 / |g_(k-1)|^2``.
- The quasi-Newton method scales the gradient with an inverse-Hessian estimate that the
  Broyden-Fletcher-Goldfarb-Shanno (BFGS) update builds from gradient changes.
- The modified Newton method uses the finite-difference gradient and Hessian. Where the Hessian
  is not positive definite, it adds the smallest tried multiple of the identity matrix that
  makes it so (Nocedal and Wright, Algorithm 3.3).

Theory:

1. The minimum lies at the end of a narrow curved valley along ``x2 = x1^2``.
2. At ``[1, 1]`` the Hessian has the eigenvalues about 0.3994 and 1001.6, so its condition
   number is about 2508: the valley is much narrower than it is long.
3. Steepest descent zig-zags across the valley and stops at the iteration limit.
4. Fletcher-Reeves directions are conjugate only on a quadratic with exact line searches. On
   this valley the search ends near ``[1, 1]`` with the status ``"stalled"``: its objective
   change falls below the tolerance before the gradient test passes. A search reports
   ``"converged"`` only when its projected gradient is small, so a stalled design is not
   certified as a minimum.
5. The curvature methods, quasi-Newton and modified Newton, converge near ``[1, 1]`` within the
   budget.

Each run is checked with the shared lesson check of ``_point_lessons.py``: the original
function is evaluated again at the returned design, and the design is compared with the
analytical minimum.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, prints
the lesson, one table row per method (iterations, termination, design, objective, distance to
``[1, 1]``, and feasibility), the Hessian at the minimum, a sentence on the conjugate-gradient
status, and the elapsed time. It records the console output in ``Console Output.txt`` and saves
two figures as Portable Network Graphics (PNG) files in a new
``RESULTS/point_gradient_search/<timestamp>`` folder below the current folder:
``search_paths.png`` (every path on the objective contours) and ``objective_error.png``
(``|f - f*|`` of the best design over the iterations). As its last file, it writes
``Results.json``: the settings, the analytical minimum, and the checked runs in one strict JSON
file. Then it shows the figures and waits until their windows close. ``results_folder=None``,
or the script option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``,
shows no window.

Limits: a finite iteration limit can stop a search before the minimum. One start illustrates
each mechanism; it does not rank the methods in general. "Feasible" in this lesson refers to the
bounds of the optimization problem only.

Start with the bowl in optimization_algorithms/tier_01_first_steps/steepest_descent.py.
Interactive path, from a
Python session started in ``designoptpy``::

    from examples.optimization_algorithms.comparisons.point_gradient_search import run
    result = run(results_folder=None, keep_figures=True)
    result.summaries[0].run.result.history[0]   # the first steepest-descent record

Experiment: ``run(initial_design=(1.2, 0.2), max_iterations=60)``. Steepest descent then ends
closer to the minimum (distance about 0.083), conjugate gradient stalls after about 41
iterations at a distance of about 0.015, and both curvature methods converge.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    ConjugateGradientOptions,
    LocalOptions,
    ModifiedNewtonOptions,
    OptimizationProblem,
    QuasiNewtonOptions,
    conjugate_gradient,
    fletcher_reeves_coefficient,
    modified_newton,
    quasi_newton,
    steepest_descent,
)
from designoptpy.point.benchmarks import rosenbrock
from designoptpy.point.methods.conjugate_gradient import ConjugacyCoefficientFunction

if TYPE_CHECKING:
    from matplotlib.figure import Figure

if TYPE_CHECKING or __package__:
    from ._point_lessons import (
        PointLesson,
        PointLessonResult,
        finite_real,
        plot_point_lesson,
        point_run,
        point_run_record,
        print_point_lesson,
        rosenbrock_hessian,
        summarize_point_result,
    )
else:
    from _point_lessons import (
        PointLesson,
        PointLessonResult,
        finite_real,
        plot_point_lesson,
        point_run,
        point_run_record,
        print_point_lesson,
        rosenbrock_hessian,
        summarize_point_result,
    )


def run(
    *,
    initial_design: Sequence[float] = (0.1, 0.5),
    max_iterations: int = 30,
    feasibility_tolerance: float = 1e-6,
    conjugacy_coefficient_function: ConjugacyCoefficientFunction = fletcher_reeves_coefficient,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PointLessonResult:
    """Run four gradient searches on the bounded Rosenbrock valley and compare their results.

    Parameters
    ----------
    initial_design : sequence of float, default=(0.1, 0.5)
        Start of every search: two finite values inside ``[0, 1.5]^2``.
    max_iterations : int, default=30
        Positive iteration limit of every search (``LocalOptions.max_iterations``).
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.
    conjugacy_coefficient_function : callable, default=fletcher_reeves_coefficient
        A function of the current projected gradient, previous projected gradient and
        previous unnormalized search direction. It returns the conjugacy coefficient.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/point_gradient_search/<timestamp>`` run folder. A
        relative path starts at the current folder. The module docstring lists the files of
        the run folder. ``Results.json`` holds the keywords of the call, the analytical
        minimum, and one record per checked run. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both options
        false, the call draws no figure.

    Returns
    -------
    PointLessonResult
        The lesson, one check per method in the order steepest descent, conjugate gradient,
        quasi-Newton, and modified Newton, and the elapsed time. ``summary.run.result`` holds
        each solver result with its history.

    Raises
    ------
    TypeError
        If ``conjugacy_coefficient_function`` is not callable, or a keyword has the wrong type.
    ValueError
        If a keyword is outside its domain. The check runs before the run folder opens, so an
        invalid input creates no folder.

    Notes
    -----
    The searches use no random numbers. The figures are shown only after the run folder
    closes, because the run folder copies the console output of the whole process while it is
    open. An error while the figures are drawn or saved closes them.
    """
    start_design = np.asarray(initial_design, dtype=np.float64)
    if (
        start_design.shape != (2,)
        or not np.all(np.isfinite(start_design))
        or np.any(start_design < 0.0)
        or np.any(start_design > 1.5)
    ):
        raise ValueError("initial_design must hold two finite values inside [0, 1.5]^2.")
    validate_integer(max_iterations, "max_iterations", minimum=1)
    if finite_real(feasibility_tolerance, "feasibility_tolerance") < 0.0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative.")
    if not callable(conjugacy_coefficient_function):
        raise TypeError("conjugacy_coefficient_function must be callable.")
    options = LocalOptions(max_iterations=max_iterations)
    conjugate_gradient_options = ConjugateGradientOptions(max_iterations=max_iterations)
    quasi_newton_options = QuasiNewtonOptions(max_iterations=max_iterations)
    modified_newton_options = ModifiedNewtonOptions(max_iterations=max_iterations)
    lesson = PointLesson(
        name="Rosenbrock valley, bounds only",
        problem=OptimizationProblem.from_bounds(
            rosenbrock, start_design, [0.0, 0.0], [1.5, 1.5], name="Rosenbrock"
        ),
        reference_points=np.array([[1.0, 1.0]]),
        reference_objective=0.0,
    )
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("point_gradient_search", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            "Minimize the Rosenbrock function (1 - x1)^2 + 100 (x2 - x1^2)^2 on [0, 1.5]^2 from "
            f"{start_design.tolist()}; analytical minimum [1, 1] with f = 0.",
            flush=True,
        )
        print(
            "Steepest descent follows the negative gradient. Conjugate gradient adds a multiple "
            "of the previous direction. Quasi-Newton scales the gradient with a BFGS "
            "inverse-Hessian estimate. Modified Newton uses the finite-difference Hessian, "
            "shifted where it is not positive definite.",
            flush=True,
        )
        start = time.perf_counter()
        problem = lesson.problem
        results = (
            ("Steepest descent", steepest_descent(problem, options=options)),
            (
                "Conjugate gradient",
                conjugate_gradient(
                    problem,
                    options=conjugate_gradient_options,
                    conjugacy_coefficient_function=conjugacy_coefficient_function,
                ),
            ),
            ("Quasi-Newton", quasi_newton(problem, options=quasi_newton_options)),
            ("Modified Newton", modified_newton(problem, options=modified_newton_options)),
        )
        summaries = tuple(
            summarize_point_result(
                lesson, point_run(method, result), feasibility_tolerance=feasibility_tolerance
            )
            for method, result in results
        )
        elapsed = time.perf_counter() - start
        print_point_lesson(lesson, summaries)
        eigenvalues = np.linalg.eigvalsh(rosenbrock_hessian(np.array([1.0, 1.0])))
        print(
            f"Hessian at [1, 1]: eigenvalues {eigenvalues[0]:.4g} and {eigenvalues[1]:.5g}, "
            f"condition number {eigenvalues[1] / eigenvalues[0]:.4g}. The valley is much "
            "narrower than it is long, so the gradient points mostly across it.",
            flush=True,
        )
        print(
            f"Conjugate gradient: status {summaries[1].termination_reason}. A stalled search "
            "ended by its objective-change stop before the stationarity test passed, so its "
            "design is not certified as a minimum.",
            flush=True,
        )
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        result = PointLessonResult(lesson=lesson, summaries=summaries, elapsed_seconds=elapsed)
        # Without a run folder and without a request to show or keep them, the figures are
        # not drawn.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import figure_style
            from designoptpy.core.plotting.figures import save_figure

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figures.extend(plot_point_lesson(lesson, summaries))
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figures[0], archive.path / "search_paths.png")
                        save_figure(figures[1], archive.path / "objective_error.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
        # The results file is the last result file of a saved run. A callable has no JSON
        # form, so the file names it.
        if archive is not None:
            assert archive.path is not None
            write_run_results(
                archive.path,
                run_name="point_gradient_search",
                elapsed_seconds=elapsed,
                settings={
                    "initial_design": [float(value) for value in start_design],
                    "max_iterations": int(max_iterations),
                    "feasibility_tolerance": float(feasibility_tolerance),
                    "conjugacy_coefficient_function": getattr(
                        conjugacy_coefficient_function,
                        "__name__",
                        type(conjugacy_coefficient_function).__name__,
                    ),
                },
                results={
                    "lesson": lesson.name,
                    "reference_points": lesson.reference_points,
                    "reference_objective": lesson.reference_objective,
                    "runs": [point_run_record(summary) for summary in summaries],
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
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare four gradient searches on the Rosenbrock valley, record the run below "
            "RESULTS in the current folder, and show the search paths and objective errors."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
