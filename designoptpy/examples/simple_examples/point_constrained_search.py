# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare five constrained searches on the Rosenbrock valley cut by ``x1 <= 0.5``.

Run from designoptpy with ``python examples/simple_examples/point_constrained_search.py``.

Problem: minimize the Rosenbrock function ``f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2`` subject to
``x1 - 0.5 <= 0`` on the box ``[0, 1.5]^2`` from ``[0.1, 0.5]``. The start lies strictly
inside the constraint, because the barrier search needs ``x1 < 0.5``. The analytical minimum is
``[0.5, 0.25]`` with ``f = 0.25`` and the inequality multiplier ``lambda = 1``.

Methods, in the order of the run:

- Sequential linear programming (SLP) solves a linear model of the objective and the constraint
  inside a move box. The lesson uses the absolute move box: the move limit times the bound
  width per coordinate.
- Sequential quadratic programming (SQP) solves a quadratic model of the objective with a linear
  model of the constraint. It keeps the finite-difference Hessian and, by default, shifts its
  diagonal where it is not positive definite.
- The penalty method minimizes the objective plus a penalty on the violation, with a
  quasi-Newton inner search, and strengthens the penalty between inner searches.
- The augmented Lagrangian method adds a multiplier estimate to the penalty and updates it after
  each inner quasi-Newton search.
- The barrier method adds a natural-log barrier that grows without bound at the constraint, so
  its designs stay strictly inside; a quasi-Newton inner search minimizes it.

Theory:

1. On ``x1 = 0.5`` the objective is ``0.25 + 100 (x2 - 0.25)^2``, so the constrained minimum is
   ``[0.5, 0.25]`` with ``f = 0.25``. There the objective gradient is ``[-1, 0]`` and the
   constraint gradient is ``[1, 0]``, so the multiplier is ``lambda = 1``.
2. SLP: the absolute move box first allows ``0.5 * 1.5 = 0.75`` per coordinate. The move limit
   adapts to the ratio of actual to predicted merit decrease. Linear models need shrinking move
   limits to resolve the curvature, so SLP needs more iterations than SQP.
3. SQP: at the start the finite-difference Hessian is indefinite (eigenvalues about -190.1 and
   204.1), so the default diagonal shift raises its smallest eigenvalue to ``1e-8``. Near the
   optimum the Hessian is positive definite, so the last steps are unshifted Newton steps.
4. Penalty: the minimizer of the quadratic penalty lies about ``lambda / p`` outside the
   boundary for the penalty factor ``p``. Exact feasibility needs ``p -> inf`` and
   ill-conditioned inner searches. With the defaults the design violates ``x1 <= 0.5`` by about
   ``9.5e-7``, close to the tolerance ``1e-6``, so another budget or start can make it
   infeasible.
5. Augmented Lagrangian: it minimizes ``f + (max(0, m + p c)^2 - m^2) / (2 p)`` with
   ``c = x1 - 0.5``, then sets ``m = max(0, m + p c)``. At ``m = lambda = 1`` the optimum is
   stationary for every ``p > 0``, so ``p`` can stay finite. Convergence needs feasibility,
   projected stationarity of the Lagrangian, and complementarity ``m c = 0``. The inner
   objective tolerance ``1e-12`` avoids an early inner stop that the outer stationarity check
   would reject.
6. Barrier: the design stays inside, about ``mu / lambda`` from the boundary for the barrier
   factor ``mu``. The inner finite-difference step ``h`` is absolute
   (``use_relative_step_size=False``), ``1e-8`` by default. A difference stencil around the
   design then stays inside the barrier domain while ``mu / lambda > h``. The library default,
   the relative step ``cbrt(eps) max(|x_i|, 1)`` (about ``6.1e-6``), would cross the boundary
   once the design is that close to it. The penalty search uses the same inner settings.

Each run is checked with the shared lesson check of ``point_lessons.py``: the original
function and the constraint are evaluated again at the returned design, and the design is
compared with the analytical minimum.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, prints
the lesson, one table row per method, the start Hessian, the augmented-Lagrangian multiplier
beside its analytical value 1, and the elapsed time. It records the console output in
``Console Output.txt`` and saves two figures as Portable Network Graphics (PNG) files in a new
``RESULTS/point_constrained_search/<timestamp>`` folder below the current folder:
``search_paths.png`` (every path on the objective contours with the constraint boundary) and
``objective_error.png``. As its last file, it writes ``Results.json``: the settings, the
analytical minimum, the checked runs, and the final multiplier in one strict JSON file. Then it
shows the figures and waits until their windows close. ``results_folder=None``, or the script
option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window.

Limits: a finite iteration limit can stop a search before the minimum. One start illustrates
each mechanism; it does not rank the methods in general. "Feasible" in this lesson refers to the
constraint and the bounds of the optimization problem only.

Interactive path, from a Python session started in ``designoptpy``::

    from examples.simple_examples.point_constrained_search import run
    result = run(results_folder=None, keep_figures=True)
    result.augmented_lagrangian_multiplier
    result.summaries[0].run.result.history[0]   # the first SLP record

Experiment: ``run(move_limit=0.05)``. The smaller move box makes SLP take more iterations
(about 22, at a distance of about 4.9e-5).
"""

from __future__ import annotations

import argparse
import functools
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    AugmentedLagrangianOptions,
    LocalOptions,
    NonlinearConstraints,
    OptimizationProblem,
    PenaltyOptions,
    SimplexOptions,
    SlpOptions,
    SqpOptions,
    augmented_lagrangian,
    penalty_barrier,
    quasi_newton,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from designoptpy.point.benchmarks import rosenbrock
from designoptpy.point.methods.sequential_linear_programming import MoveLimitFunction

if TYPE_CHECKING:
    from matplotlib.figure import Figure

if TYPE_CHECKING or __package__:
    from .point_lessons import (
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
    from point_lessons import (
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedLessonResult(PointLessonResult):
    """Store the checked runs of the constrained lesson and the final multiplier.

    Attributes
    ----------
    augmented_lagrangian_multiplier : float | None
        Final multiplier of ``x1 - 0.5 <= 0`` of the augmented Lagrangian search
        (``inequality_multipliers[0]``); the analytical value is 1. None when the result holds
        no multiplier.
    """

    augmented_lagrangian_multiplier: float | None


def x1_at_most_half(points: FloatArray) -> FloatArray:
    """Return the inequality residual ``x1 - 0.5`` (feasible at or below zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals, shape (n_samples, 1).
    """
    return points[:, [0]] - 0.5


def _positive(value: float, name: str) -> float:
    """Return a positive, finite lesson setting.

    Parameters
    ----------
    value : float
        Candidate setting.
    name : str
        Keyword name used in the error message.

    Returns
    -------
    float
        ``value`` as a built-in float.

    Raises
    ------
    TypeError
        If ``value`` is not a real number.
    ValueError
        If ``value`` is not finite or not positive.
    """
    real = finite_real(value, name)
    if real <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return real


def run(
    *,
    initial_design: Sequence[float] = (0.1, 0.5),
    max_iterations: int = 30,
    feasibility_tolerance: float = 1e-6,
    simplex_tolerance: float = 1e-6,
    move_limit: float = 0.5,
    relative_move_limit: bool = False,
    move_limit_function: MoveLimitFunction | None = None,
    inner_gradient_step: float = 1e-8,
    inner_objective_tolerance: float = 1e-12,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedLessonResult:
    """Run five constrained searches on the cut Rosenbrock valley and compare their results.

    Parameters
    ----------
    initial_design : sequence of float, default=(0.1, 0.5)
        Start of every search: two finite values inside ``[0, 1.5]^2`` with ``x1 < 0.5``.
    max_iterations : int, default=30
        Positive iteration limit of every outer loop and of every inner quasi-Newton search.
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.
    simplex_tolerance : float, default=1e-6
        Positive simplex tolerance of the SLP subproblems (``SimplexOptions.tolerance``). The
        constraint feasibility of SLP keeps its default ``1e-6``.
    move_limit : float, default=0.5
        Positive initial and largest SLP move limit.
    relative_move_limit : bool, default=False
        False uses the absolute SLP move box, the move limit times the bound width; True scales
        it by ``max(|x_i|, 1)`` per coordinate.
    move_limit_function : MoveLimitFunction or None, default=None
        Custom SLP move-box callback that replaces both built-in rules.
    inner_gradient_step : float, default=1e-8
        Positive absolute finite-difference step of the inner quasi-Newton searches of the
        penalty and barrier methods (``LocalOptions.gradient_step`` with
        ``use_relative_step_size=False``).
    inner_objective_tolerance : float, default=1e-12
        Positive objective-change tolerance of the inner augmented-Lagrangian searches
        (``LocalOptions.objective_tolerance``).
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/point_constrained_search/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``search_paths.png`` and ``objective_error.png``. Its last
        file is ``Results.json``, with the keywords of the call, the analytical minimum, one
        record per checked run, and the final augmented-Lagrangian multiplier. None writes no
        file.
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
    ConstrainedLessonResult
        The lesson, one check per method in the order SLP, SQP, penalty, augmented Lagrangian,
        and barrier, the elapsed time, and the final augmented-Lagrangian multiplier.

    Raises
    ------
    TypeError
        If ``move_limit_function`` is neither callable nor None, ``relative_move_limit`` is not
        a Boolean, or a keyword has the wrong type.
    ValueError
        If a keyword is outside its domain. The check runs before the run folder opens, so an
        invalid input creates no folder.

    Notes
    -----
    The searches use no random numbers. The penalty and barrier inner searches are
    ``functools.partial`` objects of ``quasi_newton``. The barrier gives ``+inf`` outside the
    constraint, so its partial declares ``supports_infinite_objective = True``, the documented
    way to state that the inner search handles such values. The views are shown only after the
    run folder closes, because the run folder copies the console output of the whole process
    while it is open. An error while the views are drawn or saved closes them.
    """
    start_design = np.asarray(initial_design, dtype=np.float64)
    if (
        start_design.shape != (2,)
        or not np.all(np.isfinite(start_design))
        or np.any(start_design < 0.0)
        or np.any(start_design > 1.5)
        or start_design[0] >= 0.5
    ):
        raise ValueError(
            "initial_design must lie in [0, 1.5]^2 with x1 < 0.5, so that the barrier search "
            "starts strictly inside the constraint."
        )
    validate_integer(max_iterations, "max_iterations", minimum=1)
    if finite_real(feasibility_tolerance, "feasibility_tolerance") < 0.0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative.")
    for value, name in (
        (simplex_tolerance, "simplex_tolerance"),
        (move_limit, "move_limit"),
        (inner_gradient_step, "inner_gradient_step"),
        (inner_objective_tolerance, "inner_objective_tolerance"),
    ):
        _positive(value, name)
    if not isinstance(relative_move_limit, (bool, np.bool_)):
        raise TypeError("relative_move_limit must be a Boolean.")
    if move_limit_function is not None and not callable(move_limit_function):
        raise TypeError("move_limit_function must be callable or None.")
    slp_options = SlpOptions(
        max_iterations=max_iterations,
        move_limit=move_limit,
        simplex_options=SimplexOptions(tolerance=simplex_tolerance),
    )
    sqp_options = SqpOptions(max_iterations=max_iterations)
    penalty_options = PenaltyOptions(max_iterations=max_iterations)
    # The absolute inner step keeps the barrier stencil inside the constraint (theory item 6).
    inner_options = LocalOptions(
        max_iterations=max_iterations,
        gradient_step=inner_gradient_step,
        use_relative_step_size=False,
    )
    augmented_options = AugmentedLagrangianOptions(
        max_iterations=max_iterations,
        inner_options=LocalOptions(
            max_iterations=max_iterations, objective_tolerance=inner_objective_tolerance
        ),
    )
    penalty_inner = functools.partial(quasi_newton, options=inner_options)
    barrier_inner = functools.partial(quasi_newton, options=inner_options)
    # A wrapper does not inherit the declaration of the wrapped solver, so it states it.
    barrier_inner.supports_infinite_objective = True  # type: ignore[attr-defined]
    lesson = PointLesson(
        name="Rosenbrock valley with x1 <= 0.5",
        problem=OptimizationProblem.from_bounds(
            rosenbrock,
            start_design,
            [0.0, 0.0],
            [1.5, 1.5],
            constraints=NonlinearConstraints(inequality=x1_at_most_half),
            name="Rosenbrock with x1 <= 0.5",
        ),
        reference_points=np.array([[0.5, 0.25]]),
        reference_objective=0.25,
    )
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("point_constrained_search", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            "Minimize the Rosenbrock function (1 - x1)^2 + 100 (x2 - x1^2)^2 subject to "
            f"x1 <= 0.5 on [0, 1.5]^2 from {start_design.tolist()}; analytical minimum "
            "[0.5, 0.25] with f = 0.25 and multiplier 1.",
            flush=True,
        )
        print(
            "SLP and SQP solve linear and quadratic models in each iteration. The penalty, "
            "augmented-Lagrangian, and barrier methods solve a sequence of bound-constrained "
            "quasi-Newton subproblems with a constraint term in the objective.",
            flush=True,
        )
        start = time.perf_counter()
        problem = lesson.problem
        slp = sequential_linear_programming(
            problem,
            options=slp_options,
            relative_move_limit=bool(relative_move_limit),
            move_limit_function=move_limit_function,
        )
        sqp = sequential_quadratic_programming(problem, options=sqp_options)
        penalty = penalty_barrier(problem, base_optimizer=penalty_inner, options=penalty_options)
        augmented = augmented_lagrangian(problem, options=augmented_options)
        barrier = penalty_barrier(
            problem, base_optimizer=barrier_inner, options=penalty_options, barrier=True
        )
        results = (
            ("SLP", slp),
            ("SQP", sqp),
            ("Penalty", penalty),
            ("Augmented Lagrangian", augmented),
            ("Barrier", barrier),
        )
        summaries = tuple(
            summarize_point_result(
                lesson, point_run(method, result), feasibility_tolerance=feasibility_tolerance
            )
            for method, result in results
        )
        elapsed = time.perf_counter() - start
        print_point_lesson(lesson, summaries)
        eigenvalues = np.linalg.eigvalsh(rosenbrock_hessian(start_design))
        print(
            f"Hessian at the start: eigenvalues {eigenvalues[0]:.4g} and {eigenvalues[1]:.4g}. "
            "An indefinite Hessian has no minimum of its quadratic model, so the default "
            "diagonal shift of SQP raises the smallest eigenvalue to 1e-8.",
            flush=True,
        )
        multipliers = augmented.inequality_multipliers
        multiplier = None if multipliers is None else float(np.asarray(multipliers)[0])
        print(
            "Augmented-Lagrangian multiplier of x1 <= 0.5: "
            f"{'unavailable' if multiplier is None else f'{multiplier:.6g}'} "
            "(analytical value 1)",
            flush=True,
        )
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        result = ConstrainedLessonResult(
            lesson=lesson,
            summaries=summaries,
            elapsed_seconds=elapsed,
            augmented_lagrangian_multiplier=multiplier,
        )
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
                run_name="point_constrained_search",
                elapsed_seconds=elapsed,
                settings={
                    "initial_design": [float(value) for value in start_design],
                    "max_iterations": int(max_iterations),
                    "feasibility_tolerance": float(feasibility_tolerance),
                    "simplex_tolerance": float(simplex_tolerance),
                    "move_limit": float(move_limit),
                    "relative_move_limit": bool(relative_move_limit),
                    "move_limit_function": (
                        None
                        if move_limit_function is None
                        else getattr(
                            move_limit_function,
                            "__name__",
                            type(move_limit_function).__name__,
                        )
                    ),
                    "inner_gradient_step": float(inner_gradient_step),
                    "inner_objective_tolerance": float(inner_objective_tolerance),
                },
                results={
                    "lesson": lesson.name,
                    "reference_points": lesson.reference_points,
                    "reference_objective": lesson.reference_objective,
                    "runs": [point_run_record(summary) for summary in summaries],
                    "augmented_lagrangian_multiplier": multiplier,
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
            "Compare five constrained searches on the Rosenbrock valley cut by x1 <= 0.5, record "
            "the run below RESULTS in the current folder, and show the search paths and "
            "objective errors."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
