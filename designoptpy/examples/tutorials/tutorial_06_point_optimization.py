# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 06: minimize a distance, then a performance score, with one point solver.

The problem. Three design variables lie in ``[-6, 6]``. The system function is the distance
``d = |x|`` of a design from the origin, the system function idea of tutorial 01. A design
is good when ``2 <= d <= 5``, so the good designs fill a hollow sphere. Two bounded point
optimizations start at ``[3, 1, 1]`` with the same point solver:

1. Distance minimization. The objective is ``d``, and the inequality residuals
   ``[d - 5, 2 - d]`` must be at most zero. The analytical answer is the inner radius,
   ``d = 2``.
2. Performance-score minimization. The evaluator converts ``d`` into the deficit of the
   requirement ``2 <= d <= 5``, and the default scores rank the designs: a good design gets
   the negative weighted geometric mean of its satisfied margins, and a bad design gets the
   weighted norm of its violations. The analytical answer is the balanced midpoint
   ``d = 3.5``, with the score ``-0.5``.

An independent check then measures the distance of each returned candidate and compares it
with its analytical answer.

A call of :func:`run`, and also direct execution, prints one summary line per optimization,
the comparison table, and the elapsed time. It records the console output in a new
``RESULTS/tutorial_06_point_optimization/<timestamp>`` folder below the current folder, saves
the figure ``candidates.png`` (the two limit spheres, the initial design, and both candidates
in 3-D), writes ``Results.json`` (the settings, both runs, and both checks in one strict JSON
file), and then shows the figure. ``results_folder=None``, or the script option
``--no-save``, writes no file.

Theory, in five parts:

1. Point optimization searches for one design that minimizes an objective ``J(x)`` subject to
   ``g(x) <= 0`` and ``lower <= x <= upper``. A worked example: minimize
   ``(x1 - 2)**2 + (x2 - 1)**2`` subject to ``x1 + x2 <= 2``. The unconstrained minimum
   ``(2, 1)`` violates the constraint, so the constrained minimum lies on the line
   ``x1 + x2 = 2``: it is ``(1.5, 0.5)`` with the objective 0.5.
2. Distance minimization maps the response of the system function to an objective and to
   constraint residuals (``optimize_quantities_of_interest``). The two residuals keep the
   design inside the shell, and the smallest distance on the shell is the inner radius 2.
3. Score minimization (``optimize_performance_score``) needs no objective of its own. The one
   requirement ``2 <= d <= 5`` gives one deficit column, the larger of the two side deficits
   ``(2 - d) / 3`` and ``(d - 5) / 3``. Inside the shell the good-design score is therefore
   ``-min(d - 2, 5 - d) / 3``. It is smallest at the midpoint ``d = 3.5``, where the margin
   ``(3.5 - 2) / 3 = 0.5`` gives the score ``-0.5``. This score has a kink at the midpoint: its
   minimum is not smooth, so a gradient-based solver approaches a nonsmooth minimum. The
   default ``sqp`` still reaches it. The geometric score is invariant to a common positive
   weight, so the performance weight 100 changes only the scores of bad designs and does not
   move this optimum. The physical feasibility weight scales only the physical constraint
   residuals; this problem has no physical requirement.
4. The independent check measures each candidate again: its distance, whether every
   coordinate lies in ``[-6, 6]``, and whether ``2 <= d <= 5`` holds exactly, without a
   tolerance. A returned design has no tolerance interval, so a candidate on the active limit
   that the solver left ``1e-11`` outside it fails the exact check, although it is the right
   answer within the solver tolerance.
5. Solver choice. Every scalar solver name of ``list_solvers(problem_family="scalar")`` is
   accepted, and the status and the check report each run truthfully. The constrained and
   population methods respect the distance inequalities: ``"sqp"`` (sequential quadratic
   programming, the default), ``"slp"``, ``"mma"``, ``"augmented-lagrangian"``,
   ``"pattern-search"``, ``"scipy-minimize"`` (SciPy SLSQP, the library default of the
   mapped workflows), ``"covariance-matrix-adaptation"``, ``"genetic-algorithm"``,
   ``"differential-evolution"``, ``"particle-swarm"``, ``"sampling"``,
   ``"scipy-differential-evolution"``, and ``"bayesian"``. The bound-only and unconstrained
   methods ignore the inequalities, so their distance run returns a design at or near the
   origin with the status ``infeasible`` or ``stalled``: ``"trust-region"``,
   ``"limited-memory-bfgs"``, ``"nelder-mead"``, ``"steepest-descent"``,
   ``"conjugate-gradient"``, ``"quasi-newton"``, and ``"modified-newton"``. A constrained
   method can also stop before the kinked score minimum, for example ``"mma"`` at its
   iteration limit; the status and the check table then report it. ``"bayesian"`` checks the
   distance constraints with true-model rows at every acquisition, so its default run takes
   minutes; pass a smaller ``BayesianOptions(rng=4, max_iterations=...)`` for a short run. A
   Pareto search (``optimize_quantities_of_interest_pareto``) needs two or more objective
   columns and returns nondominated designs; give the distance run a second objective column
   to try it.

Limits: a returned design has no tolerance interval. Iteration and evaluation limits bound the
work and do not establish global optimality. The same seed repeats a random solver.

Measured with the default call (``"sqp"``, seed 4) on one development computer: distance
minimization returned the distance 1.99999999996 (status ``converged``, 71 evaluations), so
the exact requirement check reports it 4e-11 outside the inner sphere, and score
minimization returned the distance 3.50000000003 with the score -0.49999999999. Both runs
together took about 1 s. Other solvers with their default settings (distance, then score
run): ``"pattern-search"`` 2.000004 and 3.499999; ``"genetic-algorithm"`` 2.00005 (status
``max_iterations``) and 3.4997; ``"sampling"`` 2.0023 and 3.4999 (status
``max_evaluations`` after 1001 rows each); ``"mma"`` 2.0000001, but its score run stops at its
iteration limit after 13001 evaluations with the distance 3.41; ``"trust-region"`` returns
the origin for the distance run (status ``infeasible``).

Interactive path (from a Python session started in ``designoptpy``)::

    from examples.tutorials.tutorial_06_point_optimization import run
    from designoptpy.point import SqpOptions, list_solvers

    result = run()
    result.distance_check, result.score_check
    run(options=SqpOptions(max_iterations=3))
    run(solver="genetic-algorithm")
    run(solver="pattern-search")
    run(solver="sampling")
    [spec.name for spec in list_solvers(problem_family="scalar")]
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import CallableMapping
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    EvaluationBudget,
    MappedOptimizationResult,
    list_solvers,
    optimize_performance_score,
    optimize_quantities_of_interest,
)
from designoptpy.point.workflow_dispatch import SolverOptions
from designoptpy.sso import MappingEvaluator

if TYPE_CHECKING or __package__:
    from ._lesson_records import seed_record
else:
    from _lesson_records import seed_record

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D

#: Lower bounds of the three design variables.
DESIGN_LOWER: Final = np.full(3, -6.0)
#: Upper bounds of the three design variables.
DESIGN_UPPER: Final = np.full(3, 6.0)
#: Smallest good distance from the origin: the inner sphere.
LOWER_LIMIT: Final = 2.0
#: Largest good distance from the origin: the outer sphere.
UPPER_LIMIT: Final = 5.0
#: Starting design of both optimizations.
INITIAL_DESIGN: Final = np.array([3.0, 1.0, 1.0])
#: Analytical answer of distance minimization: the inner radius.
DISTANCE_REFERENCE: Final = 2.0
#: Analytical answer of score minimization: the balanced midpoint of the shell.
SCORE_REFERENCE: Final = 3.5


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


def distance_objective(performance: FloatArray, physical: FloatArray) -> FloatArray:
    """Return the distance as the objective of distance minimization.

    Parameters
    ----------
    performance : ndarray of shape (n_samples, 1)
        Distances from the origin, the performance response of the mapping.
    physical : ndarray of shape (n_samples, 0)
        Physical feasibility response; this problem has none.

    Returns
    -------
    ndarray of shape (n_samples,)
        One objective value per design: its distance.
    """
    del physical
    return performance[:, 0]


def distance_limits(performance: FloatArray, physical: FloatArray) -> FloatArray:
    """Return the inequality residuals of the shell ``2 <= d <= 5``.

    Parameters
    ----------
    performance : ndarray of shape (n_samples, 1)
        Distances from the origin.
    physical : ndarray of shape (n_samples, 0)
        Physical feasibility response; this problem has none.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        ``[d - 5, 2 - d]`` per design. A design satisfies both limits when every residual is
        at most zero (the convention ``c(x) <= 0``).
    """
    del physical
    distance = performance[:, 0]
    return np.column_stack((distance - UPPER_LIMIT, LOWER_LIMIT - distance))


@dataclass(frozen=True, slots=True, eq=False)
class DistanceCheck(ImmutableArrayRecord):
    """Check one returned candidate against its analytical reference distance.

    Attributes
    ----------
    distance : float
        Distance of the candidate from the origin, nonnegative.
    is_within_bounds : bool
        True when every coordinate lies in ``[-6, 6]`` (inclusive).
    requirements_satisfied : bool
        True when ``2 <= distance <= 5`` holds exactly, without a tolerance.
    reference_distance : float
        Analytical answer: 2 for distance minimization, 3.5 for score minimization.
    distance_gap : float
        ``|distance - reference_distance|``, nonnegative.
    """

    distance: float
    is_within_bounds: bool
    requirements_satisfied: bool
    reference_distance: float
    distance_gap: float


@dataclass(frozen=True, slots=True, eq=False)
class PointLessonResult(ImmutableArrayRecord):
    """Store both optimizations, their independent checks, and the elapsed time.

    Attributes
    ----------
    distance : MappedOptimizationResult
        Distance minimization.
    score : MappedOptimizationResult
        Performance-score minimization.
    distance_check, score_check : DistanceCheck
        Independent checks of the two returned candidates.
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, through the figure saving.
    """

    distance: MappedOptimizationResult
    score: MappedOptimizationResult
    distance_check: DistanceCheck
    score_check: DistanceCheck
    elapsed_seconds: float


def check_distance(design: ArrayLike, reference_distance: float) -> DistanceCheck:
    """Measure the distance of a candidate and compare it with an analytical reference.

    Parameters
    ----------
    design : array_like of shape (3,) or (1, 3)
        Finite real candidate design.
    reference_distance : float
        Analytical reference distance.

    Returns
    -------
    DistanceCheck
        The distance, the bounds check, the exact requirement check, the reference, and
        the gap ``|distance - reference_distance|``.

    Raises
    ------
    ValueError
        If ``design`` is not a finite real design of three coordinates, or if its distance
        exceeds the largest float64 value (about ``1.8e308``).

    Notes
    -----
    The check uses no tolerance: a candidate that lies ``1e-11`` outside a limit fails the
    requirement check. The bounds are inclusive.

    The distance is ``np.linalg.norm`` of the coordinates: the square root of their sum of
    squares. This sum overflows to infinity for coordinates above about ``1e154``. Only then
    the check uses ``math.hypot``, which divides the coordinates by the largest magnitude
    before it squares them, so a finite design with a representable distance gives a finite
    distance. The two calculations can differ in the last bit. At a limit, that bit decides
    the requirement flag. For example, ``[-4.838667046891125, -1.002488839492492,
    -0.7630971995905388]`` has the sum-of-squares distance 5.0, which satisfies the
    requirements, and the ``math.hypot`` distance 5.000000000000001, which does not. The
    check therefore keeps the sum of squares for every design whose sum does not overflow.
    """
    values = np.asarray(design)
    if (
        np.iscomplexobj(values)
        or not np.issubdtype(values.dtype, np.number)
        or values.shape not in ((3,), (1, 3))
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("design must be a finite three-coordinate design")
    coordinates = np.asarray(values, dtype=np.float64).reshape(3)
    with np.errstate(over="ignore"):
        distance = float(np.linalg.norm(coordinates))
    if not math.isfinite(distance):
        # The finite coordinates make only an overflowing sum of squares infinite.
        distance = math.hypot(*(float(value) for value in coordinates))
        if not math.isfinite(distance):
            raise ValueError("the distance of design exceeds the float64 range")
    return DistanceCheck(
        distance=distance,
        is_within_bounds=bool(
            np.all(coordinates >= DESIGN_LOWER) and np.all(coordinates <= DESIGN_UPPER)
        ),
        requirements_satisfied=LOWER_LIMIT <= distance <= UPPER_LIMIT,
        reference_distance=float(reference_distance),
        distance_gap=abs(distance - float(reference_distance)),
    )


def _yes_no(value: bool | None) -> str:
    """Return ``"yes"``, ``"no"``, or ``"unavailable"`` for a printed flag.

    Parameters
    ----------
    value : bool or None
        Flag to print; None means unavailable.

    Returns
    -------
    str
        The printed word.
    """
    if value is None:
        return "unavailable"
    return "yes" if value else "no"


def _check_weight(value: float, name: str) -> float:
    """Return a checked positive finite weight.

    Parameters
    ----------
    value : float
        Candidate weight.
    name : str
        Keyword name for the error messages.

    Returns
    -------
    float
        The weight as a float.

    Raises
    ------
    TypeError
        If the weight is a Boolean or not a real number.
    ValueError
        If the weight is not positive and finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    weight = float(value)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return weight


def _draw_candidates(distance_design: FloatArray, score_design: FloatArray) -> Figure:
    """Draw the two limit spheres, the initial design, and both returned candidates in 3-D.

    Parameters
    ----------
    distance_design, score_design : ndarray of shape (3,)
        Returned candidates of distance and score minimization.

    Returns
    -------
    Figure
        A pyplot figure with one 3-D axes. The caller saves, shows, and closes it. The figure
        is closed when drawing fails.

    Notes
    -----
    The spheres are requirement limits and the initial design is a reference, so they are
    neutral grey. The candidates have item colors without a good or bad meaning: blue for
    the distance candidate and purple for the score candidate. Call it inside
    ``figure_style()``.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.geometry import plot_sphere_3d
    from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color

    # The legend stands beside the three-dimensional view, so the figure is wider than a
    # square and the view keeps a square region of its own.
    figure = plt.figure(figsize=(8.0, 6.0))
    try:
        axes = cast("Axes3D", figure.add_subplot(projection="3d"))
        for radius, label in (
            # Math text: the text font of the figure style has no "<" or ">" glyph.
            (UPPER_LIMIT, r"boundary r = 5 (good: distance $\leq$ 5)"),
            (LOWER_LIMIT, r"boundary r = 2 (good: distance $\geq$ 2)"),
        ):
            plot_sphere_3d(
                axes,
                np.zeros(3),
                radius,
                number_points=40,
                color=NEUTRAL_COLOR,
                alpha=0.3,
                linewidth=0.0,
                label=label,
            )
        for design, style in (
            (INITIAL_DESIGN, {"marker": "x", "color": NEUTRAL_COLOR, "label": "initial design"}),
            (
                distance_design,
                {
                    "marker": "o",
                    "markerfacecolor": "none",
                    "color": item_color(0),
                    "label": "returned candidate (distance)",
                },
            ),
            (
                score_design,
                {
                    "marker": "o",
                    "markerfacecolor": "none",
                    "color": item_color(3),
                    "label": "returned candidate (score)",
                },
            ),
        ):
            axes.plot(
                [design[0]],
                [design[1]],
                [design[2]],
                linestyle="none",
                markersize=10,
                markeredgewidth=2,
                **style,
            )
        axes.set_xlim(-6.0, 6.0)
        axes.set_ylim(-6.0, 6.0)
        axes.set_zlim(-6.0, 6.0)
        axes.set_box_aspect((1.0, 1.0, 1.0))
        axes.set_xlabel("$x_1$")
        axes.set_ylabel("$x_2$")
        axes.set_zlabel("$x_3$")
        axes.minorticks_on()
        figure.legend(loc="outside right center", frameon=False)
    except BaseException:
        plt.close(figure)
        raise
    return figure


def run(
    *,
    solver: str = "sqp",
    options: SolverOptions | None = None,
    evaluation_budget: int | None = None,
    performance_weight: float = 100.0,
    physical_feasibility_weight: float = 1.0,
    rng: int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PointLessonResult:
    """Minimize the distance and the performance score with one solver, and check both.

    Parameters
    ----------
    solver : str, default="sqp"
        A scalar solver name of ``list_solvers(problem_family="scalar")``. ``"sqp"`` is the
        native sequential quadratic programming method. The module docstring names the
        methods that respect the distance inequalities and those that ignore them.
    options : solver options record or None, default=None
        Options record of the selected solver, passed unchanged to both runs. None passes
        ``OptionsType(rng=rng)`` when the options type of the solver has an ``rng`` field,
        so a random solver repeats its results with the seed, and otherwise the solver
        defaults.
    evaluation_budget : int or None, default=None
        Positive largest number of model rows of each run, as
        ``EvaluationBudget(total=evaluation_budget)``; each run gets its own budget. None
        sets no cap.
    performance_weight : float, default=100.0
        Positive finite weight of the performance deficits in the score.
    physical_feasibility_weight : float, default=1.0
        Positive finite scale of the physical constraint residuals of the score run.
    rng : int or None, default=4
        Nonnegative integer seed of a random solver, or None for fresh entropy. A Generator is
        not accepted, because solver options records hold their own seeds.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_06_point_optimization/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output, the figure ``candidates.png``, a Portable Network Graphics (PNG)
        file, and ``Results.json``, the settings, both runs, and both checks. The options
        record has no JSON form, so the file records the solver name and the seed only. None
        writes no file. Source files are never copied.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns, for further interaction, for
        example to rotate the view. With ``show_figures``, the window opens and the call
        returns without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``.

    Returns
    -------
    PointLessonResult
        Both optimization results, both independent checks, and the elapsed time.

    Raises
    ------
    ValueError
        If ``solver`` is not a scalar solver name, if ``evaluation_budget`` is below one, if a
        weight is not positive and finite, or if ``rng`` is negative.
    TypeError
        If ``evaluation_budget`` or ``rng`` is not an integer, or a weight is not a number.

    Notes
    -----
    Every input is checked before the run folder is created, so an invalid input writes no
    file. With ``results_folder=None`` and both figure options false, no figure is drawn and
    Matplotlib is not imported. A figure that fails to draw or save is closed before the
    error propagates.
    """
    specs = {spec.name: spec for spec in list_solvers(problem_family="scalar")}
    if solver not in specs:
        raise ValueError(
            "solver must be a scalar solver name of list_solvers(): " + ", ".join(sorted(specs))
        )
    if evaluation_budget is not None:
        evaluation_budget = validate_integer(evaluation_budget, "evaluation_budget", minimum=1)
    performance_weight = _check_weight(performance_weight, "performance_weight")
    physical_feasibility_weight = _check_weight(
        physical_feasibility_weight, "physical_feasibility_weight"
    )
    if rng is not None:
        rng = validate_integer(rng, "rng", minimum=0)
    if options is None:
        # A random solver keeps its seed in its options record. Give it the lesson seed, so
        # the same seed repeats the results; other solvers run with their defaults.
        options_type = specs[solver].load()[1]
        if options_type is not None and any(
            entry.name == "rng" for entry in dataclasses.fields(cast(type, options_type))
        ):
            make_options: Callable[..., SolverOptions] = options_type
            options = make_options(rng=rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_06_point_optimization", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = time.perf_counter()
        # Each run gets its own budget, so the first run cannot use up the second.
        budgets = [
            None if evaluation_budget is None else EvaluationBudget(total=evaluation_budget)
            for _ in range(2)
        ]

        # Optimization 1: the distance is the objective, and the shell limits are the
        # inequality residuals.
        distance = optimize_quantities_of_interest(
            CallableMapping(distance_from_center),
            INITIAL_DESIGN,
            DESIGN_LOWER,
            DESIGN_UPPER,
            distance_objective,
            inequality=distance_limits,
            solver=solver,
            options=options,
            evaluation_budget=budgets[0],
        )
        # Optimization 2: the evaluator converts the distance into the deficit of 2 <= d <= 5,
        # and the default scores rank the designs. Every variable varies.
        score = optimize_performance_score(
            MappingEvaluator(
                distance_from_center, performance_lower=LOWER_LIMIT, performance_upper=UPPER_LIMIT
            ),
            INITIAL_DESIGN,
            DESIGN_LOWER,
            DESIGN_UPPER,
            performance_weight=performance_weight,
            physical_feasibility_weight=physical_feasibility_weight,
            fixed_variables=np.zeros(3, dtype=bool),
            solver=solver,
            options=options,
            evaluation_budget=budgets[1],
        )
        for label, result in (("Distance minimization", distance), ("Score minimization", score)):
            run_result = result.optimization
            print(
                f"{label}: solver {solver}, status {run_result.status.value}, "
                f"success {_yes_no(run_result.success)}, "
                f"feasible {_yes_no(run_result.feasible)}, objective {result.objective:.6g}, "
                f"{result.number_of_evaluations} evaluations, "
                f"{run_result.n_iterations} iterations",
                flush=True,
            )

        # Independent checks of the returned candidates.
        distance_check = check_distance(distance.design, DISTANCE_REFERENCE)
        score_check = check_distance(score.design, SCORE_REFERENCE)
        print("Comparison with the analytical reference distances")
        print(
            f"  {'Candidate':<22} {'Distance':>10} {'Reference':>10} {'Gap':>10} "
            f"{'In bounds':>10} {'Satisfied':>10}"
        )
        for label, check in (
            ("Distance minimization", distance_check),
            ("Score minimization", score_check),
        ):
            print(
                f"  {label:<22} {check.distance:10.6f} {check.reference_distance:10.6f} "
                f"{check.distance_gap:10.3g} {_yes_no(check.is_within_bounds):>10} "
                f"{_yes_no(check.requirements_satisfied):>10}"
            )
        print(
            "  Satisfied is the exact check 2 <= distance <= 5 without a tolerance; a candidate "
            "on a limit can miss it by rounding.",
            flush=True,
        )

        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_style

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figures.append(_draw_candidates(distance.design, score.design))
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figures[0], archive.path / "candidates.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed_seconds = time.perf_counter() - start
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        # The results file of a saved run. The solver options record has no JSON form, so the
        # file records the solver name and the seed. A NaN objective means that no design was
        # evaluated, so it is written as unavailable.
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="tutorial_06_point_optimization",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "solver": solver,
                    "evaluation_budget": evaluation_budget,
                    "performance_weight": performance_weight,
                    "physical_feasibility_weight": physical_feasibility_weight,
                    "seed": seed_record(rng),
                },
                results={
                    **{
                        name: {
                            "design": [float(value) for value in result.design],
                            "status": result.optimization.status.value,
                            "success": bool(result.optimization.success),
                            "feasible": result.optimization.feasible,
                            "objective": (
                                None if math.isnan(result.objective) else float(result.objective)
                            ),
                            "evaluations": result.number_of_evaluations,
                            "iterations": result.optimization.n_iterations,
                        }
                        for name, result in (("distance", distance), ("score", score))
                    },
                    **{
                        name: {
                            "distance": check.distance,
                            "is_within_bounds": check.is_within_bounds,
                            "requirements_satisfied": check.requirements_satisfied,
                            "reference_distance": check.reference_distance,
                            "distance_gap": check.distance_gap,
                        }
                        for name, check in (
                            ("distance_check", distance_check),
                            ("score_check", score_check),
                        )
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
    return PointLessonResult(
        distance=distance,
        score=score,
        distance_check=distance_check,
        score_check=score_check,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 06, record it below RESULTS in the current folder, and show its figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records of the optimizations while they run.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
