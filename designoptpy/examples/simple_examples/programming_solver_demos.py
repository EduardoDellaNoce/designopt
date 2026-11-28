# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve five small programs with hand-derived solutions: LP, QP, SLP, SQP, and MMA.

Run from designoptpy with ``python examples/simple_examples/programming_solver_demos.py``.
Each demo defines a two-variable problem whose solution follows from a short derivation, calls
one DesignOptPy solver, and checks the returned design independently with the shared lesson
check of ``point_lessons.py``. The check evaluates the original callbacks again: the largest
constraint or bound excess, the distance to the reference design, and the objective error.

The five problems:

1. Linear program (LP). Minimize ``f(x) = -30 x1 - 80 x2`` subject to ``x1 + x2 <= 18``,
   ``x1 + 2 x2 <= 20``, ``-x1 + x2 <= 4``, and ``0 <= x1, x2 <= 10``. Reference ``[4, 8]``
   with ``f = -760``, where the second and third inequalities are active. Proof of optimality:
   the multipliers ``110/3`` and ``20/3`` of the active rows give
   ``30 x1 + 80 x2 = (110/3)(x1 + 2 x2) + (20/3)(-x1 + x2) <= (110/3) 20 + (20/3) 4 = 760``
   for every feasible design, and the reference attains the bound. The simplex method moves
   from vertex to vertex of the feasible polygon; a bounded linear objective reaches its
   optimum at a vertex.
2. Quadratic program (QP). Minimize ``f(x) = 0.5 x1^2 + x2^2 - x1 x2 - 2 x1 - 6 x2`` subject to
   ``x1 + x2 <= 2``, ``-x1 + 2 x2 <= 2``, ``2 x1 + x2 <= 3``, and ``0 <= x1, x2 <= 1.5``, from
   ``[0.1, 0.1]``. Reference ``[2/3, 4/3]`` with ``f = -74/9``. The first two rows are active
   with the multipliers ``28/9`` and ``4/9``: the gradient ``[x1 - x2 - 2, 2 x2 - x1 - 6]`` at
   the reference is ``[-8/3, -4]``, and ``(28/9) [1, 1] + (4/9) [-1, 2] = [8/3, 4]``
   balances it. The Hessian ``[[1, -1], [-1, 2]]`` is positive definite, so this stationary
   feasible design is the unique global minimum. The demo solves the program twice: with the
   callback solver, which recovers the coefficients itself, and with explicitly recovered
   coefficients and the coefficient active-set solver.
3. Sequential linear programming (SLP). The linear program of item 1 on the larger box
   ``0 <= x1, x2 <= 20`` from ``[0.1, 0.1]``. Each iteration solves a linear model of the
   objective and the constraints inside a move box. The model of an affine problem is exact,
   so one subproblem without a move box would reach the optimum. The move limits make the
   iterative mechanism visible: the default relative move box allows
   ``move_limit * max(|x_i|, 1)`` per coordinate, and the move limit shrinks after a step whose
   actual merit decrease falls short of the predicted one.
4. Sequential quadratic programming (SQP). The quadratic program of item 2 from ``[0.1, 0.1]``.
   Each iteration solves a quadratic model of the objective with linear models of the
   constraints. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update builds the Hessian estimate
   from gradient changes, so it needs no Hessian evaluation. The golden-section line search
   selects the step with a merit function that adds weighted constraint violations to the
   objective.
5. Method of moving asymptotes (MMA). Minimize ``f(x) = (x1 - 1)^2 + (x2 - 2)^2`` subject to
   ``x1 + x2 <= 2``, ``x1 - 2 x2 = 0``, and ``-2 <= x1, x2 <= 4``, from ``[0, 0]``. Reference
   ``[4/3, 2/3]`` with ``f = 17/9``: with ``x2 = t``, the equality gives ``x1 = 2 t``, the
   inequality ``t <= 2/3``, and the objective ``5 t^2 - 8 t + 5``. Its unconstrained minimum
   ``t = 4/5`` violates the inequality, so ``t = 2/3``, with both constraints active and the
   bounds slack. MMA replaces the objective and the inequality by reciprocal approximations
   with a pole (an asymptote) on each side of the design; the equality uses a linear
   approximation.

The experiments, one per solver family, run in every call of :func:`run`:

- One simplex pivot (``max_iterations=1``) stops at a vertex before the optimum: the design is
  feasible, but the run is not a useful completion.
- A larger SLP move limit (2 instead of 0.5) needs fewer iterations, because the linear model is
  exact.
- The finite-difference Hessian in SQP (``use_bfgs=False``) also reaches the reference, but it
  evaluates Hessians, which the BFGS update does not.
- Closer initial MMA asymptotes (``initial_asymptote_fraction=0.1`` instead of 1) give a larger
  model curvature and a shorter first step.

Limits: ``feasible`` checks the original constraints and the bounds; the solver status records
the stop decision of the solver; a useful completion needs both a feasible design and solver
success. A finite iteration limit and a stopping tolerance can leave an approximate result.
"Feasible" in these demos refers to the constraints and bounds of the optimization problem
only.

What a run prints, saves, and shows: a call of :func:`run`, and also direct execution, prints
each problem and one check line per run, the multipliers and the dual lower bound of the linear
program, the recovered quadratic-program coefficients, the SQP work counts, one sentence per
experiment, and the elapsed time. It records the console output in ``Console Output.txt`` and
saves the result dashboards of the five default runs as Portable Network Graphics (PNG) files
in a new ``RESULTS/programming_solver_demos/<timestamp>`` folder below the current folder. As
its last file, it writes ``Results.json``, the ten checked runs in one strict JSON file. Then
it shows the dashboards and waits until their windows close. ``results_folder=None``, or the
script option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, shows no
window.

Interactive path, from a Python session started in ``designoptpy``::

    from examples.simple_examples.programming_solver_demos import (
        linear_programming_demo, sequential_linear_programming_demo, run)
    summary = sequential_linear_programming_demo(move_limit=2.0)   # prints, writes no file
    summary.run.n_iterations, summary.run.result.history[0]
    results = run(results_folder=None, keep_figures=True)

Each demo function prints its lines and returns its check; it writes no file and draws no
figure. Change one keyword at a time to see its effect.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.point import (
    ActiveSetOptions,
    BacktrackingOptions,
    Bounds,
    GoldenSectionOptions,
    MmaOptions,
    NonlinearConstraints,
    OptimizationProblem,
    QuadraticProgram,
    SimplexOptions,
    SlpOptions,
    SqpOptions,
    method_of_moving_asymptotes,
    optimization_linear_programming,
    optimization_quadratic_programming,
    sequential_linear_programming,
    sequential_quadratic_programming,
    solve_quadratic_program,
)
from designoptpy.point.coefficients import extract_program_coefficients
from designoptpy.point.methods.sequential_linear_programming import MoveLimitFunction

if TYPE_CHECKING:
    from matplotlib.figure import Figure

if TYPE_CHECKING or __package__:
    from .point_lessons import (
        PointLesson,
        PointRunSummary,
        point_run,
        point_run_record,
        summarize_point_result,
    )
else:
    from point_lessons import (
        PointLesson,
        PointRunSummary,
        point_run,
        point_run_record,
        summarize_point_result,
    )


def linear_objective(points: FloatArray) -> FloatArray:
    """Return the linear-program objective ``-30 x1 - 80 x2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Objective values, shape (n_samples,). The minimum on the feasible polygon is -760 at
        ``[4, 8]``.
    """
    return -30.0 * points[:, 0] - 80.0 * points[:, 1]


def linear_inequalities(points: FloatArray) -> FloatArray:
    """Return the three linear-program inequality residuals (feasible at or below zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals ``[x1 + x2 - 18, x1 + 2 x2 - 20, -x1 + x2 - 4]``, shape (n_samples, 3).
    """
    x1, x2 = points[:, 0], points[:, 1]
    return np.column_stack((x1 + x2 - 18.0, x1 + 2.0 * x2 - 20.0, -x1 + x2 - 4.0))


def quadratic_objective(points: FloatArray) -> FloatArray:
    """Return the quadratic-program objective for each design row.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        ``0.5 x1^2 + x2^2 - x1 x2 - 2 x1 - 6 x2``, shape (n_samples,). The constrained minimum
        is ``-74/9`` at ``[2/3, 4/3]``.
    """
    x1, x2 = points[:, 0], points[:, 1]
    return 0.5 * x1**2 + x2**2 - x1 * x2 - 2.0 * x1 - 6.0 * x2


def quadratic_inequalities(points: FloatArray) -> FloatArray:
    """Return the three quadratic-program inequality residuals (feasible at or below zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals ``[x1 + x2 - 2, -x1 + 2 x2 - 2, 2 x1 + x2 - 3]``, shape (n_samples, 3).
    """
    x1, x2 = points[:, 0], points[:, 1]
    return np.column_stack((x1 + x2 - 2.0, -x1 + 2.0 * x2 - 2.0, 2.0 * x1 + x2 - 3.0))


def asymptotes_objective(points: FloatArray) -> FloatArray:
    """Return the moving-asymptotes objective ``(x1 - 1)^2 + (x2 - 2)^2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Objective values, shape (n_samples,). The constrained minimum is ``17/9`` at
        ``[4/3, 2/3]``.
    """
    return (points[:, 0] - 1.0) ** 2 + (points[:, 1] - 2.0) ** 2


def asymptotes_inequality(points: FloatArray) -> FloatArray:
    """Return the moving-asymptotes inequality residual ``x1 + x2 - 2`` (feasible at or below 0).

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


def asymptotes_equality(points: FloatArray) -> FloatArray:
    """Return the moving-asymptotes equality residual ``x1 - 2 x2`` (satisfied at zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals, shape (n_samples, 1).
    """
    return points[:, [0]] - 2.0 * points[:, [1]]


def _check_tolerance(feasibility_tolerance: float) -> None:
    """Check the feasibility tolerance of a demo before any model call.

    Parameters
    ----------
    feasibility_tolerance : float
        Candidate tolerance.

    Returns
    -------
    None
        The function returns nothing for a finite, nonnegative real tolerance.

    Raises
    ------
    TypeError
        If the tolerance is a Boolean or not a real number.
    ValueError
        If the tolerance is negative or not finite.
    """
    if isinstance(feasibility_tolerance, (bool, np.bool_)) or not isinstance(
        feasibility_tolerance, (int, float, np.integer, np.floating)
    ):
        raise TypeError("feasibility_tolerance must be a real number.")
    if not np.isfinite(feasibility_tolerance) or feasibility_tolerance < 0.0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative.")


def _number(value: float | None, specification: str = ".3g") -> str:
    """Format an optional number, with ``n/a`` for an unavailable value.

    Parameters
    ----------
    value : float or None
        Number to format.
    specification : str, default=".3g"
        Format specification of the number.

    Returns
    -------
    str
        The formatted number, or ``"n/a"`` for None.
    """
    return "n/a" if value is None else format(value, specification)


def _vector(values: FloatArray | None) -> str:
    """Format an optional vector with four significant digits per entry.

    Parameters
    ----------
    values : FloatArray or None
        Vector to format.

    Returns
    -------
    str
        ``"[v1, v2, ...]"``, or ``"unavailable"`` for None.
    """
    if values is None:
        return "unavailable"
    return "[" + ", ".join(f"{value:.4g}" for value in np.asarray(values).reshape(-1)) + "]"


def _print_check(summary: PointRunSummary) -> None:
    """Print the check line of one demo run.

    Parameters
    ----------
    summary : PointRunSummary
        Independent check of the run.

    Returns
    -------
    None
        The function prints one line with ``flush=True``.
    """
    feasible = "unavailable" if summary.feasible is None else str(summary.feasible)
    print(
        f"{summary.run.method}: status {summary.termination_reason}; iterations "
        f"{summary.run.n_iterations}; feasible {feasible}; useful completion "
        f"{summary.useful_completion}; distance to reference "
        f"{_number(summary.reference_distance)}; objective error "
        f"{_number(summary.objective_error)}",
        flush=True,
    )


def _linear_lesson(upper: float) -> PointLesson:
    """Return the linear-program lesson on the box ``[0, upper]^2``.

    Parameters
    ----------
    upper : float
        Upper bound of both variables: 10 for the LP demo, 20 for the SLP demo.

    Returns
    -------
    PointLesson
        Original callbacks, start ``[0.1, 0.1]``, reference ``[4, 8]``, and objective -760.
    """
    problem = OptimizationProblem.from_bounds(
        linear_objective,
        [0.1, 0.1],
        [0.0, 0.0],
        [upper, upper],
        constraints=NonlinearConstraints(inequality=linear_inequalities),
        name="linear program",
    )
    return PointLesson(
        name="Linear program",
        problem=problem,
        reference_points=np.array([[4.0, 8.0]]),
        reference_objective=-760.0,
    )


def _quadratic_lesson() -> PointLesson:
    """Return the quadratic-program lesson on the box ``[0, 1.5]^2``.

    Returns
    -------
    PointLesson
        Original callbacks, start ``[0.1, 0.1]``, reference ``[2/3, 4/3]``, and objective
        ``-74/9``.
    """
    problem = OptimizationProblem.from_bounds(
        quadratic_objective,
        [0.1, 0.1],
        [0.0, 0.0],
        [1.5, 1.5],
        constraints=NonlinearConstraints(inequality=quadratic_inequalities),
        name="quadratic program",
    )
    return PointLesson(
        name="Quadratic program",
        problem=problem,
        reference_points=np.array([[2.0 / 3.0, 4.0 / 3.0]]),
        reference_objective=-74.0 / 9.0,
    )


def linear_programming_demo(
    *, max_iterations: int = 30, tolerance: float = 1e-6, feasibility_tolerance: float = 1e-6
) -> PointRunSummary:
    """Solve the linear program with the callback simplex solver and check the result.

    Parameters
    ----------
    max_iterations : int, default=30
        Nonnegative pivot limit of both simplex phases (``SimplexOptions.max_iterations``).
    tolerance : float, default=1e-6
        Positive simplex tolerance of the basis, feasibility, and reduced-cost tests
        (``SimplexOptions.tolerance``).
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.

    Returns
    -------
    PointRunSummary
        Check of the run, method ``"Linear program"`` (``"Linear program, <n> pivot(s)"`` for
        another pivot limit). ``summary.run.result`` is the ``LinearProgrammingResult``.

    Raises
    ------
    TypeError, ValueError
        If a keyword is outside its domain; ``SimplexOptions`` checks its own fields before
        any model call.

    Notes
    -----
    The function prints the problem, the check line, and the multipliers of the three
    inequalities and the dual lower bound of the simplex certificate, beside their analytical
    values. A stopped run has no certificate, so these print ``unavailable``. The initial design
    ``[0.1, 0.1]`` supplies only the dimension and the bound check; the simplex does not start
    there.
    """
    _check_tolerance(feasibility_tolerance)
    options = SimplexOptions(max_iterations=max_iterations, tolerance=tolerance)
    lesson = _linear_lesson(10.0)
    method = (
        "Linear program" if max_iterations == 30 else f"Linear program, {max_iterations} pivot(s)"
    )
    print(
        "Linear program: minimize -30 x1 - 80 x2 subject to x1 + x2 <= 18, x1 + 2 x2 <= 20, "
        "-x1 + x2 <= 4, 0 <= x <= 10; reference [4, 8], objective -760.",
        flush=True,
    )
    result = optimization_linear_programming(
        linear_objective,
        [0.1, 0.1],
        [0.0, 0.0],
        [10.0, 10.0],
        linear_inequalities,
        options=options,
    )
    summary = summarize_point_result(
        lesson, point_run(method, result), feasibility_tolerance=feasibility_tolerance
    )
    _print_check(summary)
    bound = "unavailable" if result.dual_lower_bound is None else f"{result.dual_lower_bound:.6g}"
    print(
        f"  multipliers of the three inequalities {_vector(result.inequality_multipliers)}; "
        f"analytical 0, 110/3 = 36.67, 20/3 = 6.667; dual lower bound {bound} "
        "(analytical -760)",
        flush=True,
    )
    return summary


def quadratic_programming_demo(
    *, max_iterations: int = 30, tolerance: float = 1e-6, feasibility_tolerance: float = 1e-6
) -> tuple[PointRunSummary, PointRunSummary]:
    """Solve the quadratic program by the callback route and by the coefficient route.

    Parameters
    ----------
    max_iterations : int, default=30
        Positive active-set iteration limit (``ActiveSetOptions.max_iterations``).
    tolerance : float, default=1e-6
        Positive active-set tolerance of the activity, residual, and primal-dual gap tests
        (``ActiveSetOptions.tolerance``).
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.

    Returns
    -------
    callback_route : PointRunSummary
        Check of ``optimization_quadratic_programming``, which recovers the coefficients from
        the callbacks itself. Method ``"Quadratic program, callback route"``.
    coefficient_route : PointRunSummary
        Check of ``solve_quadratic_program`` on the coefficients that
        ``extract_program_coefficients`` recovered. Method
        ``"Quadratic program, coefficient route"``.

    Raises
    ------
    TypeError, ValueError
        If a keyword is outside its domain; ``ActiveSetOptions`` checks its own fields before
        any model call.

    Notes
    -----
    Both checks use the original callbacks, not the recovered model, so they stay independent
    of the coefficient recovery. The function prints the problem, both check lines, the
    multipliers of the three supplied rows of the callback route (the result appends the bound
    rows after them), and the recovered coefficients. The standard form is
    ``0.5 x.T @ quadratic @ x + linear @ x + constant`` with
    ``inequality @ x <= inequality_bound``. The written constraints ``A x + b <= 0`` have
    ``b = -inequality_bound``, so the bound entries have the opposite sign of ``b``.
    """
    _check_tolerance(feasibility_tolerance)
    options = ActiveSetOptions(max_iterations=max_iterations, tolerance=tolerance)
    lesson = _quadratic_lesson()
    print(
        "Quadratic program: minimize 0.5 x1^2 + x2^2 - x1 x2 - 2 x1 - 6 x2 subject to "
        "x1 + x2 <= 2, -x1 + 2 x2 <= 2, 2 x1 + x2 <= 3, 0 <= x <= 1.5; reference [2/3, 4/3], "
        "objective -74/9 = -8.222.",
        flush=True,
    )
    callback_result = optimization_quadratic_programming(
        quadratic_objective,
        [0.1, 0.1],
        [0.0, 0.0],
        [1.5, 1.5],
        quadratic_inequalities,
        options=options,
    )
    callback_route = summarize_point_result(
        lesson,
        point_run("Quadratic program, callback route", callback_result),
        feasibility_tolerance=feasibility_tolerance,
    )
    _print_check(callback_route)
    print(
        "  multipliers of the three inequalities "
        f"{_vector(callback_result.inequality_multipliers[:3])}; analytical 28/9 = 3.111, "
        "4/9 = 0.4444, 0",
        flush=True,
    )
    coefficients = extract_program_coefficients(
        quadratic_objective, quadratic_inequalities, None, 2, programming="quadratic"
    )
    program = QuadraticProgram.from_coefficients(
        coefficients, Bounds(np.array([0.0, 0.0]), np.array([1.5, 1.5]))
    )
    coefficient_result = solve_quadratic_program(program, [0.1, 0.1], options=options)
    coefficient_route = summarize_point_result(
        lesson,
        point_run("Quadratic program, coefficient route", coefficient_result),
        feasibility_tolerance=feasibility_tolerance,
    )
    _print_check(coefficient_route)
    quadratic = coefficients.quadratic
    print(
        "  recovered coefficients: quadratic "
        f"{'none' if quadratic is None else np.round(quadratic, 10).tolist()} "
        "(analytical [[1, -1], [-1, 2]]), linear "
        f"{np.round(coefficients.linear, 10).tolist()} (analytical [-2, -6]), constant "
        f"{coefficients.constant:.4g}",
        flush=True,
    )
    print(
        f"  inequality {np.round(coefficients.inequality, 10).tolist()} (analytical "
        "[[1, 1], [-1, 2], [2, 1]]), inequality_bound "
        f"{np.round(coefficients.inequality_bound, 10).tolist()} (analytical [2, 2, 3])",
        flush=True,
    )
    return callback_route, coefficient_route


def sequential_linear_programming_demo(
    *,
    max_iterations: int = 500,
    tolerance: float = 1e-6,
    move_limit: float = 0.5,
    minimum_move_limit: float = 0.1,
    relative_move_limit: bool = True,
    move_limit_function: MoveLimitFunction | None = None,
    feasibility_tolerance: float = 1e-6,
) -> PointRunSummary:
    """Solve the linear program on ``[0, 20]^2`` with sequential linear programming.

    Parameters
    ----------
    max_iterations : int, default=500
        Positive iteration limit (``SlpOptions.max_iterations``).
    tolerance : float, default=1e-6
        Positive simplex tolerance of the subproblems and slope tolerance of the final check
        (``SimplexOptions.tolerance`` and ``SlpOptions.optimality_tolerance``). The
        objective-change tolerance keeps the ``SlpOptions`` default ``1e-6``.
    move_limit : float, default=0.5
        Positive initial and largest move limit.
    minimum_move_limit : float, default=0.1
        Positive smallest move limit.
    relative_move_limit : bool, default=True
        True scales the move box by ``max(|x_i|, 1)`` per coordinate; False uses the move limit
        times the bound width.
    move_limit_function : MoveLimitFunction or None, default=None
        Custom move-box callback that replaces both built-in rules.
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.

    Returns
    -------
    PointRunSummary
        Check of the run, method ``"Sequential linear programming, move limit <m>"``.

    Raises
    ------
    TypeError, ValueError
        If a keyword is outside its domain; ``SlpOptions`` checks its own fields before any
        model call.

    Notes
    -----
    The linear model of an affine problem is exact, so the move box alone sets the number of
    iterations. A larger move limit therefore needs fewer iterations here.
    """
    _check_tolerance(feasibility_tolerance)
    options = SlpOptions(
        max_iterations=max_iterations,
        move_limit=move_limit,
        minimum_move_limit=minimum_move_limit,
        optimality_tolerance=tolerance,
        simplex_options=SimplexOptions(tolerance=tolerance),
    )
    lesson = _linear_lesson(20.0)
    print(
        "Sequential linear programming: the linear program on 0 <= x <= 20 from [0.1, 0.1]; "
        "reference [4, 8], objective -760.",
        flush=True,
    )
    result = sequential_linear_programming(
        lesson.problem,
        options=options,
        relative_move_limit=relative_move_limit,
        move_limit_function=move_limit_function,
    )
    summary = summarize_point_result(
        lesson,
        point_run(f"Sequential linear programming, move limit {move_limit:g}", result),
        feasibility_tolerance=feasibility_tolerance,
    )
    _print_check(summary)
    return summary


def sequential_quadratic_programming_demo(
    *,
    max_iterations: int = 30,
    tolerance: float = 1e-6,
    use_bfgs: bool = True,
    line_search_options: GoldenSectionOptions | BacktrackingOptions | None = None,
    feasibility_tolerance: float = 1e-6,
) -> PointRunSummary:
    """Solve the quadratic program with sequential quadratic programming.

    Parameters
    ----------
    max_iterations : int, default=30
        Positive iteration limit (``SqpOptions.max_iterations``).
    tolerance : float, default=1e-6
        Positive absolute objective-change tolerance of the stop test (``SqpOptions.tolerance``).
    use_bfgs : bool, default=True
        True builds the Hessian estimate with BFGS updates; False evaluates a finite-difference
        Hessian.
    line_search_options : GoldenSectionOptions, BacktrackingOptions, or None, default=None
        Merit line search. None uses ``GoldenSectionOptions()``.
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.

    Returns
    -------
    PointRunSummary
        Check of the run, method ``"Sequential quadratic programming, BFGS"`` or
        ``"Sequential quadratic programming, finite-difference Hessian"``.

    Raises
    ------
    TypeError, ValueError
        If a keyword is outside its domain; ``SqpOptions`` checks its own fields before any
        model call.

    Notes
    -----
    The function prints the problem, the check line, and the work of the run: objective rows,
    gradient evaluations, and Hessian evaluations.
    """
    _check_tolerance(feasibility_tolerance)
    options = SqpOptions(
        max_iterations=max_iterations,
        tolerance=tolerance,
        use_bfgs=use_bfgs,
        line_search_options=(
            GoldenSectionOptions() if line_search_options is None else line_search_options
        ),
    )
    lesson = _quadratic_lesson()
    print(
        "Sequential quadratic programming: the quadratic program from [0.1, 0.1]; "
        "reference [2/3, 4/3], objective -74/9.",
        flush=True,
    )
    result = sequential_quadratic_programming(lesson.problem, options=options)
    method = (
        "Sequential quadratic programming, BFGS"
        if use_bfgs
        else "Sequential quadratic programming, finite-difference Hessian"
    )
    summary = summarize_point_result(
        lesson, point_run(method, result), feasibility_tolerance=feasibility_tolerance
    )
    _print_check(summary)
    counts = result.counts
    print(
        f"  work: {counts.objective} objective rows, {counts.gradient} gradient evaluations, "
        f"{counts.hessian} Hessian evaluations",
        flush=True,
    )
    return summary


def moving_asymptotes_demo(
    *,
    max_iterations: int = 100,
    initial_asymptote_fraction: float = 1.0,
    feasibility_tolerance: float = 1e-6,
) -> PointRunSummary:
    """Solve the equality-constrained bowl with the method of moving asymptotes.

    Parameters
    ----------
    max_iterations : int, default=100
        Positive iteration limit (``MmaOptions.max_iterations``).
    initial_asymptote_fraction : float, default=1.0
        Positive distance of the first asymptotes from the design, in design widths
        (``MmaOptions.initial_asymptote_fraction``).
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance of the independent check.

    Returns
    -------
    PointRunSummary
        Check of the run, method ``"Moving asymptotes, initial fraction <f>"``.

    Raises
    ------
    TypeError, ValueError
        If a keyword is outside its domain; ``MmaOptions`` checks its own fields before any
        model call.

    Notes
    -----
    Closer asymptotes give the reciprocal approximation a larger curvature, so the first step
    is shorter.
    """
    _check_tolerance(feasibility_tolerance)
    options = MmaOptions(
        max_iterations=max_iterations, initial_asymptote_fraction=initial_asymptote_fraction
    )
    problem = OptimizationProblem.from_bounds(
        asymptotes_objective,
        [0.0, 0.0],
        [-2.0, -2.0],
        [4.0, 4.0],
        constraints=NonlinearConstraints(
            inequality=asymptotes_inequality, equality=asymptotes_equality
        ),
        name="moving asymptotes",
    )
    lesson = PointLesson(
        name="Moving asymptotes",
        problem=problem,
        reference_points=np.array([[4.0 / 3.0, 2.0 / 3.0]]),
        reference_objective=17.0 / 9.0,
    )
    print(
        "Moving asymptotes: minimize (x1 - 1)^2 + (x2 - 2)^2 subject to x1 + x2 <= 2, "
        "x1 - 2 x2 = 0, -2 <= x <= 4; reference [4/3, 2/3], objective 17/9 = 1.889.",
        flush=True,
    )
    result = method_of_moving_asymptotes(problem, options=options)
    summary = summarize_point_result(
        lesson,
        point_run(f"Moving asymptotes, initial fraction {initial_asymptote_fraction:g}", result),
        feasibility_tolerance=feasibility_tolerance,
    )
    _print_check(summary)
    return summary


def first_step_length(summary: PointRunSummary) -> float:
    """Return the length of the first recorded step of a checked run.

    Parameters
    ----------
    summary : PointRunSummary
        Check whose run path has at least two rows.

    Returns
    -------
    float
        ``||path[1] - path[0]||``, the Euclidean length of the first step, ``>= 0``. NaN when
        the path has fewer than two rows.
    """
    path = summary.run.path
    if path.shape[0] < 2:
        return float("nan")
    return float(np.linalg.norm(path[1] - path[0]))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ProgrammingDemoResults(ImmutableArrayRecord):
    """Store the ten checked runs of :func:`run`.

    Attributes
    ----------
    linear_programming, linear_programming_one_pivot : PointRunSummary
        The linear program with 30 pivots and with one pivot.
    quadratic_programming_callback, quadratic_programming_coefficients : PointRunSummary
        The quadratic program by the callback route and by the coefficient route.
    sequential_linear_programming, sequential_linear_programming_large_move : PointRunSummary
        Sequential linear programming with the move limits 0.5 and 2.
    sequential_quadratic_programming_bfgs : PointRunSummary
        Sequential quadratic programming with BFGS updates.
    sequential_quadratic_programming_finite_difference : PointRunSummary
        Sequential quadratic programming with the finite-difference Hessian.
    moving_asymptotes, moving_asymptotes_close_asymptotes : PointRunSummary
        The method of moving asymptotes with the initial fractions 1 and 0.1.
    elapsed_seconds : float
        Nonnegative wall-clock time of the ten runs and their checks, in seconds. It depends on
        the computer and its load.

    Notes
    -----
    ``summary.run.result`` of each field holds the solver result with its history.
    """

    linear_programming: PointRunSummary
    linear_programming_one_pivot: PointRunSummary
    quadratic_programming_callback: PointRunSummary
    quadratic_programming_coefficients: PointRunSummary
    sequential_linear_programming: PointRunSummary
    sequential_linear_programming_large_move: PointRunSummary
    sequential_quadratic_programming_bfgs: PointRunSummary
    sequential_quadratic_programming_finite_difference: PointRunSummary
    moving_asymptotes: PointRunSummary
    moving_asymptotes_close_asymptotes: PointRunSummary
    elapsed_seconds: float


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ProgrammingDemoResults:
    """Run the five programming demos and their four experiments, then draw five dashboards.

    The call runs, in this order: the linear program with 30 pivots and with one pivot, the
    quadratic program by both routes, sequential linear programming with the move limits 0.5
    and 2, sequential quadratic programming with BFGS updates and with the finite-difference
    Hessian, and the method of moving asymptotes with the initial fractions 1 and 0.1. After
    each experiment pair, it prints one sentence that compares the pair. It then prints the
    elapsed time and draws the result dashboard (``plot_point_optimization_results``) of the
    five default runs; the quadratic program shows its callback route.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/programming_solver_demos/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``linear_programming.png``, ``quadratic_programming.png``,
        ``sequential_linear_programming.png``, ``sequential_quadratic_programming.png``, and
        ``moving_asymptotes.png``. Its last file is ``Results.json``, with the ten checked
        runs under the field names of :class:`ProgrammingDemoResults`. None writes no file.
    show_figures : bool, default=True
        Show the dashboards after the run folder closes. Without ``keep_figures``, the call
        waits until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the dashboards open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    ProgrammingDemoResults
        The ten checked runs and the elapsed time.

    Notes
    -----
    The demos use no random numbers. The dashboards evaluate the objective and the constraints
    again on their contour grids, outside the solver counts. The views are shown only after
    the run folder closes, because the run folder copies the console output of the whole
    process while it is open. An error while the views are drawn or saved closes them.
    """
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("programming_solver_demos", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        start = time.perf_counter()
        linear = linear_programming_demo()
        one_pivot = linear_programming_demo(max_iterations=1)
        print(
            "One pivot ends the simplex at a vertex before the optimum: feasible, but not a "
            "useful completion.",
            flush=True,
        )
        callback, coefficient = quadratic_programming_demo()
        slp = sequential_linear_programming_demo()
        slp_large = sequential_linear_programming_demo(move_limit=2.0)
        print(
            "An affine model is exact, so a larger move limit needs fewer iterations "
            f"({slp_large.run.n_iterations} instead of {slp.run.n_iterations}).",
            flush=True,
        )
        sqp = sequential_quadratic_programming_demo()
        sqp_difference = sequential_quadratic_programming_demo(use_bfgs=False)
        bfgs_hessians = sqp.run.result.counts.hessian if sqp.run.result is not None else None
        difference_hessians = (
            sqp_difference.run.result.counts.hessian
            if sqp_difference.run.result is not None
            else None
        )
        print(
            "Both Hessian models reach the reference; BFGS needs no Hessian evaluations "
            f"({bfgs_hessians} instead of {difference_hessians}).",
            flush=True,
        )
        mma = moving_asymptotes_demo()
        mma_close = moving_asymptotes_demo(initial_asymptote_fraction=0.1)
        print(
            "Closer initial asymptotes give a larger model curvature and a shorter first step "
            f"({first_step_length(mma_close):.3g} instead of {first_step_length(mma):.3g}).",
            flush=True,
        )
        elapsed = time.perf_counter() - start
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        results = ProgrammingDemoResults(
            linear_programming=linear,
            linear_programming_one_pivot=one_pivot,
            quadratic_programming_callback=callback,
            quadratic_programming_coefficients=coefficient,
            sequential_linear_programming=slp,
            sequential_linear_programming_large_move=slp_large,
            sequential_quadratic_programming_bfgs=sqp,
            sequential_quadratic_programming_finite_difference=sqp_difference,
            moving_asymptotes=mma,
            moving_asymptotes_close_asymptotes=mma_close,
            elapsed_seconds=elapsed,
        )
        # Without a run folder and without a request to show or keep them, the views are
        # not drawn.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting import figure_style
            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.point.plotting import plot_point_optimization_results

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() is the style of the library views, which also set it themselves.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for name, summary in (
                        ("linear_programming", linear),
                        ("quadratic_programming", callback),
                        ("sequential_linear_programming", slp),
                        ("sequential_quadratic_programming", sqp),
                        ("moving_asymptotes", mma),
                    ):
                        assert summary.run.result is not None
                        view = plot_point_optimization_results(summary.run.result)
                        figures.append(view.figure)
                        view.figure.set_label(summary.run.method)
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(view.figure, archive.path / f"{name}.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
        # The results file is the last result file of a saved run. The run has no options;
        # the method label of each checked run names its experiment knob.
        if archive is not None:
            assert archive.path is not None
            write_run_results(
                archive.path,
                run_name="programming_solver_demos",
                elapsed_seconds=elapsed,
                settings={},
                results={
                    "linear_programming": point_run_record(linear),
                    "linear_programming_one_pivot": point_run_record(one_pivot),
                    "quadratic_programming_callback": point_run_record(callback),
                    "quadratic_programming_coefficients": point_run_record(coefficient),
                    "sequential_linear_programming": point_run_record(slp),
                    "sequential_linear_programming_large_move": point_run_record(slp_large),
                    "sequential_quadratic_programming_bfgs": point_run_record(sqp),
                    "sequential_quadratic_programming_finite_difference": point_run_record(
                        sqp_difference
                    ),
                    "moving_asymptotes": point_run_record(mma),
                    "moving_asymptotes_close_asymptotes": point_run_record(mma_close),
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
            "Solve five programs with hand-derived solutions, record the run below RESULTS in "
            "the current folder, and show the result dashboards."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
