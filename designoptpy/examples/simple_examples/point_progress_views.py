# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Replay three point searches in the progress views: gradients, line search, and constraints.

Run from designoptpy with ``python examples/simple_examples/point_progress_views.py``.

The lesson runs three searches with retained records and draws four library views:

1. Steepest descent on the Rosenbrock function ``(1 - x1)^2 + 100 (x2 - x1^2)^2`` from
   ``[-1.2, 1]`` in ``[-2, 2]^2``. The minimum is ``[1, 1]`` with the value 0.
2. Sequential quadratic programming (SQP) on ``(x1 - 2)^2 + (x2 - 1)^2`` with
   ``x1 + x2 <= 2`` from ``[0, 0]`` in ``[-1, 3]^2``. The unconstrained minimum ``[2, 1]``
   violates the constraint, so the constrained minimum ``[1.5, 0.5]`` lies on the boundary.
3. Steepest descent on the two objectives ``(x1 - 1)^2 + x2^2`` and ``x1^2 + (x2 - 1)^2`` from
   ``[1.5, -1]`` in ``[-2, 2]^2``. The default scalarization sums them; the sum is minimal at
   ``[0.5, 0.5]``.

The views, in the order of the run:

1. Gradient progress (``plot_point_gradient_progress``) of run 1: the gradient and the search
   direction at each iterate, and the accepted path on the objective contours.
2. Line-search progress (``plot_point_line_search_progress``) of the first line search of run 1:
   the trial step lengths, their objective values, and the accepted step.
3. Constraint progress (``plot_constraint_optimization_progress``) of run 2: the objective
   contours, the constraint boundary, and the path to the constrained minimum.
4. Scalarized objectives (``plot_point_scalarized_objective_results``) of run 3: each objective
   column along the path while their sum decreases.

Theory: a gradient method moves along a direction built from the gradient. A line search
chooses the step length along that direction, and its trials show how the step was accepted.
A constrained method must respect ``c(x) <= 0``; when the unconstrained minimum is infeasible,
its path ends on the boundary ``c(x) = 0``. The views replay the saved records of each search;
only the contours and the line profiles evaluate the objective again, outside the solver counts.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, prints
each search (status, iterations, final design, and reference) and one sentence per view on what
to look at. It records the console output in ``Console Output.txt`` and saves the four views
as Portable Network Graphics (PNG) files in a new ``RESULTS/point_progress_views/<timestamp>``
folder below the current folder: ``gradient_progress.png``, ``line_search_progress.png``,
``constraint_progress.png``, and ``scalarized_objectives.png``. Then it shows the views and
waits until their windows close. When the views are shown or kept with ``animate=True``, the
first three views have a slider that steps through the saved iterations; such a view is saved at
its displayed frame, the last one, and the slider is part of the image.
``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. The lesson writes no other result
file.

Interactive path, from a Python session started in ``designoptpy``::

    from designoptpy.point.plotting import plot_point_line_search_progress
    from examples.simple_examples.point_progress_views import run
    result = run(results_folder=None, keep_figures=True)   # move the sliders
    plot_point_line_search_progress(result.steepest_descent, 4)   # the fifth line search

"Feasible" in this lesson refers to the constraints and bounds of the optimization problems
only.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    LocalOptions,
    NonlinearConstraints,
    OptimizationProblem,
    SqpOptions,
    sequential_quadratic_programming,
    steepest_descent,
)
from designoptpy.point.benchmarks import rosenbrock
from designoptpy.point.methods.sequential_quadratic_programming import SqpResult
from designoptpy.point.results import GradientOptimizationResult, OptimizationResult

if TYPE_CHECKING:
    from designoptpy.point.plotting import AnimationController, PlotResult


def shifted_bowl(points: FloatArray) -> FloatArray:
    """Return ``(x1 - 2)^2 + (x2 - 1)^2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Objective values, shape (n_samples,); the unconstrained minimum is ``[2, 1]``.
    """
    return (points[:, 0] - 2.0) ** 2 + (points[:, 1] - 1.0) ** 2


def sum_at_most_two(points: FloatArray) -> FloatArray:
    """Return the inequality residual ``x1 + x2 - 2`` (feasible at or below zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals, shape (n_samples, 1).
    """
    return points[:, [0]] + points[:, [1]] - 2.0


def two_distances(points: FloatArray) -> FloatArray:
    """Return the two objective columns of the scalarized search.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Columns ``[(x1 - 1)^2 + x2^2, x1^2 + (x2 - 1)^2]``, shape (n_samples, 2). Their sum is
        minimal at ``[0.5, 0.5]``.
    """
    x1, x2 = points[:, 0], points[:, 1]
    return np.column_stack(((x1 - 1.0) ** 2 + x2**2, x1**2 + (x2 - 1.0) ** 2))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PointProgressViews(ImmutableArrayRecord):
    """Store the three searches of the lesson and the kept views.

    Attributes
    ----------
    steepest_descent : GradientOptimizationResult
        Steepest descent on the Rosenbrock function, with retained gradients and line searches.
    sequential_quadratic_programming : SqpResult
        SQP on the shifted bowl with ``x1 + x2 <= 2``, with retained constraint records.
    multiobjective : GradientOptimizationResult
        Steepest descent on the sum of two objective columns.
    views : tuple[PlotResult | AnimationController, ...]
        The four drawn views when ``keep_figures`` is True, else empty. A view with a slider is
        an ``AnimationController``; keep it referenced so that the slider keeps working.
    """

    steepest_descent: GradientOptimizationResult = field(metadata={"immutable": "opaque"})
    sequential_quadratic_programming: SqpResult = field(metadata={"immutable": "opaque"})
    multiobjective: GradientOptimizationResult = field(metadata={"immutable": "opaque"})
    views: tuple[PlotResult | AnimationController, ...] = field(
        default=(), metadata={"immutable": "opaque"}
    )


def _print_search(name: str, result: OptimizationResult, reference: str) -> None:
    """Print the status, iteration count, and final design of one search.

    Parameters
    ----------
    name : str
        Display name of the search.
    result : OptimizationResult
        Search result.
    reference : str
        Known minimum, as text.

    Returns
    -------
    None
        The function prints one line with ``flush=True``.
    """
    design = "[" + ", ".join(f"{value:.6g}" for value in result.point) + "]"
    print(
        f"{name}: status {result.status.value}; iterations {result.n_iterations}; final design "
        f"{design}; reference {reference}",
        flush=True,
    )


def run(
    *,
    max_iterations: int = 15,
    animate: bool = True,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PointProgressViews:
    """Run three point searches and replay them in four progress views.

    Parameters
    ----------
    max_iterations : int, default=15
        Positive iteration limit of every search; each retained iteration is one slider
        position.
    animate : bool, default=True
        Give the first three views a slider when they are shown or kept. Saved files show the
        displayed frame, the last. Without ``show_figures`` and ``keep_figures``, the views
        are static.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/point_progress_views/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``gradient_progress.png``, ``line_search_progress.png``,
        ``constraint_progress.png``, and ``scalarized_objectives.png``. None writes no file.
    show_figures : bool, default=True
        Show the views after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the views.
    keep_figures : bool, default=False
        Keep the views open after the call and return them in ``views``. With ``show_figures``,
        the windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no view.

    Returns
    -------
    PointProgressViews
        The three search results and, with ``keep_figures``, the four views.

    Raises
    ------
    TypeError
        If ``max_iterations`` is not an integer or ``animate`` is not a Boolean.
    ValueError
        If ``max_iterations`` is not positive. The check runs before the run folder opens, so
        an invalid input creates no folder.

    Notes
    -----
    The searches use no random numbers. The views are shown only after the run folder closes,
    because the run folder copies the console output of the whole process while it is open. An
    error while the views are drawn or saved closes them.
    """
    validate_integer(max_iterations, "max_iterations", minimum=1)
    if not isinstance(animate, (bool, np.bool_)):
        raise TypeError("animate must be a Boolean.")
    local_options = LocalOptions(max_iterations=max_iterations)
    sqp_options = SqpOptions(max_iterations=max_iterations)
    rosenbrock_problem = OptimizationProblem.from_bounds(
        rosenbrock, [-1.2, 1.0], [-2.0, -2.0], [2.0, 2.0], name="Rosenbrock"
    )
    constrained_problem = OptimizationProblem.from_bounds(
        shifted_bowl,
        [0.0, 0.0],
        [-1.0, -1.0],
        [3.0, 3.0],
        constraints=NonlinearConstraints(inequality=sum_at_most_two),
        name="shifted bowl with x1 + x2 <= 2",
    )
    multiobjective_problem = OptimizationProblem.from_bounds(
        two_distances, [1.5, -1.0], [-2.0, -2.0], [2.0, 2.0], name="two distances"
    )
    views: list[PlotResult | AnimationController] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("point_progress_views", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        descent = steepest_descent(rosenbrock_problem, options=local_options)
        _print_search("Steepest descent on Rosenbrock", descent, "[1, 1]")
        sqp = sequential_quadratic_programming(constrained_problem, options=sqp_options)
        _print_search("SQP with x1 + x2 <= 2", sqp, "[1.5, 0.5] on the boundary")
        multiobjective = steepest_descent(multiobjective_problem, options=local_options)
        _print_search("Steepest descent on the summed objectives", multiobjective, "[0.5, 0.5]")
        print(
            "Gradient progress: each arrow pair shows the gradient and the search direction at "
            "an iterate; steepest descent moves against the gradient.",
            flush=True,
        )
        print(
            "Line-search progress: the trial step lengths of the first line search, their "
            "objective values, and the accepted step.",
            flush=True,
        )
        print(
            "Constraint progress: the unconstrained minimum [2, 1] violates x1 + x2 <= 2, so the "
            "SQP path ends on the boundary.",
            flush=True,
        )
        print(
            "Scalarized objectives: each objective column along the path while their sum "
            "decreases to its minimum at [0.5, 0.5].",
            flush=True,
        )
        # Without a run folder and without a request to show or keep them, the views are not
        # drawn.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a view is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import figure_style
            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.point.plotting import (
                AnimationController,
                plot_constraint_optimization_progress,
                plot_point_gradient_progress,
                plot_point_line_search_progress,
                plot_point_scalarized_objective_results,
            )

            # A slider needs a window: a view that is only saved is drawn static.
            slider = bool(animate) and (show_figures or keep_figures)
            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    views.append(
                        plot_point_gradient_progress(
                            descent, optimization_method="Steepest descent", animate=slider
                        )
                    )
                    views.append(
                        plot_point_line_search_progress(
                            descent, 0, animate=slider, pause_between_frames=False
                        )
                    )
                    views.append(
                        plot_constraint_optimization_progress(
                            sqp, optimization_method="SQP", animate=slider
                        )
                    )
                    views.append(plot_point_scalarized_objective_results(multiobjective))
                    if archive is not None:
                        assert archive.path is not None
                        for view, name in zip(
                            views,
                            (
                                "gradient_progress",
                                "line_search_progress",
                                "constraint_progress",
                                "scalarized_objectives",
                            ),
                            strict=True,
                        ):
                            save_figure(view.figure, archive.path / f"{name}.png")
                except BaseException:
                    for view in views:
                        if isinstance(view, AnimationController):
                            view.close()
                        else:
                            plt.close(view.figure)
                    raise
    if views:
        import matplotlib.pyplot as plt

        from designoptpy.point.plotting import AnimationController

        if show_figures:
            # A blocking show returns when the user closes the windows. The local list keeps
            # the controllers referenced, so their sliders work while the windows are open.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for view in views:
                if isinstance(view, AnimationController):
                    view.close()
                else:
                    plt.close(view.figure)
    return PointProgressViews(
        steepest_descent=descent,
        sequential_quadratic_programming=sqp,
        multiobjective=multiobjective,
        views=tuple(views) if keep_figures else (),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Replay three point searches in four progress views, record the run below RESULTS "
            "in the current folder, and show the views with their sliders."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
