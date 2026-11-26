# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check point-optimization lesson runs, print a comparison table, and draw two figures.

The point-optimization lessons of this folder import this module. It is not a lesson of its
own: it has no main block, so a direct run does nothing.

Behavior:

- A :class:`PointLesson` holds one problem with known analytical minima: the
  ``OptimizationProblem``, the minima as rows of ``reference_points``, and the objective value
  at the minima.
- :func:`point_run` copies one solver result into a :class:`PointRun`, plain data: the returned
  design and objective, the status, the iteration count, the success verdict of the solver, and
  the recorded path of the best design.
- :func:`summarize_point_result` evaluates the original objective and constraints once more at
  the returned design, outside every solver count. It reports the largest constraint or bound
  excess, a feasibility verdict at one shared tolerance, the distance to the nearest analytical
  minimum, and the objective error. A nonfinite design or objective is reported as
  ``"invalid_numerical_result"`` (:data:`INVALID_NUMERICAL_RESULT`), with ``None`` for the
  unavailable values.
- :func:`print_point_lesson` prints one table row per run.
- :func:`plot_point_lesson` draws two figures of a two-variable lesson: the search path of every
  run on the objective contours, with the constraint boundaries and the analytical minima, and
  the objective error of the best design over the iterations.
- :func:`swarm_order_two_terms` gives the two sides of the order-2 stability test of a particle
  swarm.
- :func:`point_run_record` copies one checked run into a plain mapping for the results file
  ``Results.json`` of a saved lesson run.

Theory:

- A solver return alone does not establish the quality of a result. The solver reports its own
  stop decision, which a finite iteration limit or a stopping tolerance can make early. The check
  evaluates the original functions again and compares the design with the known minima. A small
  reference distance with a feasible design is the evidence that a run found a minimum. A
  ``"max_iterations"`` status does not prove that a design is poor, and ``"converged"`` does not
  prove a global minimum.
- The constraint violation is the largest entry of the excess vector: the positive inequality
  residuals, the absolute equality residuals, the bound excesses ``lower - x`` and ``x - upper``,
  and the distance of each integer coordinate to the nearest integer. The largest entry of a
  vector of magnitudes is its infinity norm. It has the units of the residuals, so a design is
  feasible at the tolerance ``t`` exactly when the violation is at most ``t``. The solvers report
  the same raw excess as ``OptimizationResult.constraint_violation``; the check recomputes it
  from the callbacks instead of reading it.
- The nearest-minimum distance subtracts the design from every reference row at once. NumPy
  expands the design vector over the rows of the reference matrix (broadcasting), and the
  smallest row norm is the distance.
- The error figure draws ``|f - f*|`` on a logarithmic axis, which shows small errors next to
  large ones. A logarithmic axis cannot show an exact zero, because ``log(0)`` does not exist,
  so the figure leaves such a point out and says so in a note.

"Feasible" in these lessons refers to the constraints and bounds of the optimization problem
only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunResultsValue
from designoptpy.core.plotting import (
    NEUTRAL_COLOR,
    darker_color,
    figure_style,
    is_light_color,
    item_color,
)
from designoptpy.point.plotting import (
    plot_constraint_boundaries_2d,
    plot_point_optimization_contour_2d,
)
from designoptpy.point.plotting.base import FIELD_LINE_COLOR
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import OptimizationResult

INVALID_NUMERICAL_RESULT: Final = "invalid_numerical_result"
"""Termination reason of a check whose design or objective is not finite."""

LESSON_CONTOUR_LEVELS: Final[tuple[float, ...]] = tuple(10.0 ** (-1.0 + k / 3.0) for k in range(13))
"""Thirteen objective contour levels ``10 ** (-1 + k / 3)``, ``k = 0, ..., 12``: 0.1 to 1000.

The logarithmic spacing keeps the low valleys of the Rosenbrock and Himmelblau functions visible
next to their steep walls."""

_MARKERS: Final[tuple[str, ...]] = ("o", "s", "D", "^", "v")
"""Marker shape of run ``i``: ``_MARKERS[i % 5]``. The fifth and later runs repeat the four item
colors, so their marker shape and dashed line keep them apart."""

_GRID_POINTS: Final = 201
"""Grid points per axis of the constraint-boundary evaluation of the path figure."""


def finite_real(value: object, name: str) -> float:
    """Return a real lesson setting as a built-in ``float`` after checking that it is finite.

    Parameters
    ----------
    value : object
        Candidate setting. A Python or NumPy integer or float is a real value; a Boolean is not.
    name : str
        Keyword or field name used in the error messages.

    Returns
    -------
    float
        ``value`` as a finite built-in float.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is NaN or infinite.

    Notes
    -----
    The lessons check every keyword before the run folder opens, so an invalid value creates no
    folder. The caller checks the domain of the value, for example a positive limit, after this
    call.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number; received {type(value).__name__}.")
    real = float(value)
    if not np.isfinite(real):
        raise ValueError(f"{name} must be finite.")
    return real


def rosenbrock_hessian(point: FloatArray) -> FloatArray:
    """Return the Hessian of the two-variable Rosenbrock function at one design.

    Parameters
    ----------
    point : FloatArray
        Finite design ``[x1, x2]``, shape (2,).

    Returns
    -------
    FloatArray
        The symmetric matrix of second derivatives of
        ``f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2``, shape (2, 2):
        ``[[2 - 400 x2 + 1200 x1^2, -400 x1], [-400 x1, 200]]``.

    Notes
    -----
    The formula comes from differentiating ``f`` twice; no callback runs. At the minimum
    ``[1, 1]`` the matrix is ``[[802, -400], [-400, 200]]``, with the eigenvalues about 0.3994
    and 1001.6. Their ratio, the condition number of about 2508, measures how much narrower the
    curved valley is than it is long.
    """
    x1, x2 = float(point[0]), float(point[1])
    return np.array([[2.0 - 400.0 * x2 + 1200.0 * x1**2, -400.0 * x1], [-400.0 * x1, 200.0]])


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PointLesson(ImmutableArrayRecord):
    """Store one lesson problem with its analytical minima.

    Attributes
    ----------
    name : str
        Display name, printed above the comparison table, for example
        ``"Rosenbrock valley, bounds only"``.
    problem : OptimizationProblem
        Objective, constraints, bounds, start, and integer variables of the lesson. The record
        keeps this object uncopied (an opaque field).
    reference_points : FloatArray
        Analytical minima, shape ``(m, n)`` with ``m >= 1`` rows and ``n`` equal to the number of
        design variables of ``problem``. Finite entries. The record stores a read-only float64
        copy.
    reference_objective : float
        Finite objective value at every analytical minimum.
    """

    name: str
    problem: OptimizationProblem = field(metadata={"immutable": "opaque"})
    reference_points: FloatArray
    reference_objective: float

    def __post_init__(self) -> None:
        """Check the problem, the analytical minima, and their objective, then freeze the arrays.

        The method has no explicit inputs. It reads the fields documented on
        :class:`PointLesson`.

        Returns
        -------
        None
            The method validates and normalizes this record in place.

        Raises
        ------
        TypeError
            If ``name`` is not a string, ``problem`` is not an ``OptimizationProblem``, or
            ``reference_objective`` is not a real number.
        ValueError
            If ``reference_points`` is not a finite ``(m, n)`` matrix with ``m >= 1`` and the
            problem dimension ``n``, or ``reference_objective`` is not finite.
        """
        if not isinstance(self.name, str):
            raise TypeError("name must be a string.")
        if not isinstance(self.problem, OptimizationProblem):
            raise TypeError("problem must be an OptimizationProblem.")
        points = np.array(self.reference_points, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[0] < 1
            or points.shape[1] != self.problem.bounds.dimension
            or not np.all(np.isfinite(points))
        ):
            raise ValueError(
                "reference_points must be a finite (m, n) matrix with m >= 1 and n equal to the "
                "problem dimension."
            )
        object.__setattr__(self, "reference_points", points)
        object.__setattr__(
            self,
            "reference_objective",
            finite_real(self.reference_objective, "reference_objective"),
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PointRun(ImmutableArrayRecord):
    """Store one solver run as plain data for the independent check.

    The record holds what the check and the figures need, so a test can build a case without a
    solver result. It accepts nonfinite designs and objectives: reporting them is the task of
    :func:`summarize_point_result`.

    Attributes
    ----------
    method : str
        Display name of the method, for example ``"Quasi-Newton"``.
    point : FloatArray
        Returned design, shape ``(n,)``.
    objective_value : float
        Returned objective. NaN when the solver returned none.
    status : str
        ``OptimizationStatus`` value of the solver, for example ``"converged"``.
    n_iterations : int
        Nonnegative number of completed solver iterations.
    solver_success : bool
        The solver's own success verdict (``result.success``).
    iterations : FloatArray
        Iteration numbers of the path rows, shape ``(k,)``: 0 for the start, then the iteration
        number of each retained record.
    path : FloatArray
        Design of each path row, shape ``(k, n)``: the start (the best initial member for a
        population method), then the design of each retained record.
    path_objectives : FloatArray
        Recorded objective of each path row, shape ``(k,)``.
    result : OptimizationResult | None
        The solver result, kept uncopied for inspection; None for a hand-built run.
    """

    method: str
    point: FloatArray
    objective_value: float
    status: str
    n_iterations: int
    solver_success: bool
    iterations: FloatArray
    path: FloatArray
    path_objectives: FloatArray
    result: OptimizationResult | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Check the shapes of the run data, then freeze the arrays.

        The method has no explicit inputs. It reads the fields documented on :class:`PointRun`.
        It checks no finiteness.

        Returns
        -------
        None
            The method normalizes this record in place.

        Raises
        ------
        TypeError
            If ``method`` or ``status`` is not a string, ``n_iterations`` is not an integer, or
            ``solver_success`` is not a Boolean.
        ValueError
            If ``point`` is not a vector, ``path`` does not have one column per design
            variable, the path rows, ``iterations``, and ``path_objectives`` differ in count, or
            ``n_iterations`` is negative.
        """
        if not isinstance(self.method, str) or not isinstance(self.status, str):
            raise TypeError("method and status must be strings.")
        if not isinstance(self.solver_success, (bool, np.bool_)):
            raise TypeError("solver_success must be a Boolean.")
        if isinstance(self.n_iterations, (bool, np.bool_)) or not isinstance(
            self.n_iterations, (int, np.integer)
        ):
            raise TypeError("n_iterations must be an integer.")
        if self.n_iterations < 0:
            raise ValueError("n_iterations must be nonnegative.")
        point = np.array(self.point, dtype=np.float64)
        iterations = np.array(self.iterations, dtype=np.float64).reshape(-1)
        objectives = np.array(self.path_objectives, dtype=np.float64).reshape(-1)
        path = np.array(self.path, dtype=np.float64)
        if point.ndim != 1:
            raise ValueError("point must be a vector.")
        if path.ndim != 2 or path.shape[1] != point.size:
            raise ValueError("path must hold one column per design variable.")
        if not path.shape[0] == iterations.size == objectives.size:
            raise ValueError("path, iterations, and path_objectives must have one entry per row.")
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "objective_value", float(self.objective_value))
        object.__setattr__(self, "n_iterations", int(self.n_iterations))
        object.__setattr__(self, "solver_success", bool(self.solver_success))
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "path_objectives", objectives)
        ImmutableArrayRecord.__post_init__(self)


def point_run(method: str, result: OptimizationResult) -> PointRun:
    """Copy one scalar solver result into a :class:`PointRun`.

    Parameters
    ----------
    method : str
        Display name of the method.
    result : OptimizationResult
        Result of a gradient, constrained, programming, or population solver. Its history
        records give the path; the solver retains them by default.

    Returns
    -------
    PointRun
        ``point`` from ``result.point``; ``objective_value`` from ``result.objective_value``
        (NaN when it is None or NaN); ``status`` from ``result.status.value``; ``n_iterations``
        and ``solver_success`` from ``result.n_iterations`` and ``result.success``;
        ``iterations`` 0 followed by the ``iteration`` of each retained record; ``path`` from
        ``result.point_history`` and ``path_objectives`` from ``result.objective_history``; and
        the result itself.

    Raises
    ------
    TypeError
        If ``result`` is not an ``OptimizationResult``, for example a Pareto archive
        (``MultiobjectiveOptimizationResult``), which has no single path.

    Notes
    -----
    The two history properties stack the start (for a population method, the best initial
    member) and the design and objective of each retained record. For the gradient,
    constrained, programming, and population methods of the lessons, the recorded objective is
    the raw objective of the recorded design.
    """
    # A Pareto archive (MultiobjectiveOptimizationResult) is not an OptimizationResult.
    if not isinstance(result, OptimizationResult):
        raise TypeError(
            "point_run needs a scalar OptimizationResult; a Pareto archive has no single path."
        )
    objective = result.objective_value
    return PointRun(
        method=method,
        point=np.asarray(result.point, dtype=np.float64).reshape(-1),
        objective_value=float("nan") if objective is None else float(objective),
        status=result.status.value,
        n_iterations=result.n_iterations,
        solver_success=result.success,
        iterations=np.array(
            [0, *(record.iteration for record in result.history)], dtype=np.float64
        ),
        path=result.point_history,
        path_objectives=np.asarray(result.objective_history, dtype=np.float64),
        result=result,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PointRunSummary(ImmutableArrayRecord):
    """Store the independent check of one run.

    Attributes
    ----------
    run : PointRun
        The checked run.
    recomputed_objective : float
        Objective evaluated again at ``run.point``. NaN when no callback ran, because the design
        is not finite.
    termination_reason : str
        ``run.status`` for a numerically valid result, else :data:`INVALID_NUMERICAL_RESULT`.
    constraint_violation : float | None
        Largest raw constraint, bound, or integer excess at the design (tolerance zero),
        ``>= 0``. None for a numerically invalid result.
    feasible : bool | None
        ``constraint_violation <= feasibility_tolerance``. None for a numerically invalid
        result.
    useful_completion : bool
        ``feasible is True`` and ``run.solver_success``.
    reference_distance : float | None
        Euclidean distance to the nearest analytical minimum. None for a nonfinite design.
    objective_error : float | None
        ``|recomputed_objective - reference_objective|``. None when the recomputed objective is
        not finite.
    """

    run: PointRun
    recomputed_objective: float
    termination_reason: str
    constraint_violation: float | None
    feasible: bool | None
    useful_completion: bool
    reference_distance: float | None
    objective_error: float | None


def summarize_point_result(
    lesson: PointLesson, run: PointRun, *, feasibility_tolerance: float = 1e-6
) -> PointRunSummary:
    """Check one returned design against the original functions and the analytical minima.

    The function evaluates the objective and every constraint source of ``lesson.problem`` once
    at ``run.point``, one row each. These calls are outside every solver count.

    Parameters
    ----------
    lesson : PointLesson
        Problem and analytical minima.
    run : PointRun
        Returned design, objective, status, and success verdict of one solver run.
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative tolerance in residual units, shared by every residual and bound.

    Returns
    -------
    PointRunSummary
        The check. The rules, in order:

        1. A nonfinite coordinate of ``run.point`` runs no callback. The recomputed objective is
           NaN, the termination reason is :data:`INVALID_NUMERICAL_RESULT`, and the violation,
           the verdict, the distance, and the error are None.
        2. Otherwise the objective and the constraints are evaluated at the design. The excess
           is ``max(0, largest residual excess, max(lower - x), max(x - upper), largest integer
           excess)``.
        3. The result is numerically valid when ``run.objective_value`` and the recomputed
           objective are both finite. A valid result keeps ``run.status`` as the termination
           reason and reports the excess and the verdict ``excess <= feasibility_tolerance``
           (a built-in ``bool``). An invalid result gets :data:`INVALID_NUMERICAL_RESULT` and
           None for both.
        4. The distance is the smallest Euclidean distance to a row of
           ``lesson.reference_points``. The error is ``|recomputed - reference_objective|``
           when the recomputed objective is finite, else None.
        5. ``useful_completion`` is ``feasible is True and run.solver_success``.

    Raises
    ------
    TypeError
        If ``feasibility_tolerance`` is not a real number.
    ValueError
        If ``feasibility_tolerance`` is negative or not finite, ``run.point`` does not have one
        entry per design variable, the objective returns more or less than one value, or a
        constraint residual at the design is not finite (malformed data).

    Notes
    -----
    The check does not replace the solver's verdict; it tests it. The verdict here uses one
    shared tolerance for every residual and the exact bounds. A solver can use per-source
    tolerances, so the two verdicts can differ near the tolerance. For example, the penalty run
    of the constrained Rosenbrock lesson violates ``x1 <= 0.5`` by about ``9.5e-7``. The
    solver-side value of the same excess is ``OptimizationResult.constraint_violation``.
    """
    if isinstance(feasibility_tolerance, (bool, np.bool_)) or not isinstance(
        feasibility_tolerance, (int, float, np.integer, np.floating)
    ):
        raise TypeError("feasibility_tolerance must be a real number.")
    tolerance = float(feasibility_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative.")
    problem = lesson.problem
    point = run.point
    if point.shape != (problem.bounds.dimension,):
        raise ValueError(
            f"run.point must have shape ({problem.bounds.dimension},), the problem dimension."
        )
    if not np.all(np.isfinite(point)):
        return PointRunSummary(
            run=run,
            recomputed_objective=float("nan"),
            termination_reason=INVALID_NUMERICAL_RESULT,
            constraint_violation=None,
            feasible=None,
            useful_completion=False,
            reference_distance=None,
            objective_error=None,
        )
    values = np.asarray(problem.objective(point[None, :]), dtype=np.float64).reshape(-1)
    if values.size != 1:
        raise ValueError("the objective must return exactly one value for the checked design.")
    recomputed = float(values[0])
    constraints = problem.evaluate_constraints(point)
    excesses = [0.0, float(constraints.violation(0.0)[0])]
    excesses.append(float(np.max(problem.bounds.lower - point)))
    excesses.append(float(np.max(point - problem.bounds.upper)))
    integer = np.asarray(problem.integer_variables, dtype=np.int64)
    if integer.size:
        excesses.append(float(np.max(np.abs(point[integer] - np.rint(point[integer])))))
    excess = max(excesses)
    valid = bool(np.isfinite(run.objective_value)) and bool(np.isfinite(recomputed))
    feasible = bool(excess <= tolerance) if valid else None
    distance = float(np.min(np.linalg.norm(lesson.reference_points - point, axis=1)))
    return PointRunSummary(
        run=run,
        recomputed_objective=recomputed,
        termination_reason=run.status if valid else INVALID_NUMERICAL_RESULT,
        constraint_violation=excess if valid else None,
        feasible=feasible,
        useful_completion=feasible is True and run.solver_success,
        reference_distance=distance,
        objective_error=(
            abs(recomputed - lesson.reference_objective) if np.isfinite(recomputed) else None
        ),
    )


def print_point_lesson(lesson: PointLesson, summaries: Sequence[PointRunSummary]) -> None:
    """Print the lesson name and one checked table row per run.

    Parameters
    ----------
    lesson : PointLesson
        Lesson whose name heads the table.
    summaries : Sequence[PointRunSummary]
        Checks in method order.

    Returns
    -------
    None
        The function prints with ``flush=True`` and returns nothing.

    Notes
    -----
    The columns are the method, the completed iterations, the termination reason, the design
    (five significant digits per coordinate), the recomputed objective, the distance to the
    nearest analytical minimum (``n/a`` when unavailable), and the verdict (``True``,
    ``False``, or ``unavailable``). The verdict is formatted as text, because a width on a
    Boolean formats its integer value: ``f"{True:>11}"`` gives ``"          1"``.
    """
    print(lesson.name, flush=True)
    print(
        f"  {'method':<24} {'iterations':>10}  {'termination':<24} {'design':<28} "
        f"{'objective':>12} {'distance':>12} {'feasible':>11}",
        flush=True,
    )
    for summary in summaries:
        run = summary.run
        design = "[" + ", ".join(f"{value:.5g}" for value in run.point) + "]"
        distance = (
            f"{'n/a':>12}"
            if summary.reference_distance is None
            else f"{summary.reference_distance:>12.3g}"
        )
        feasible = "unavailable" if summary.feasible is None else str(summary.feasible)
        print(
            f"  {run.method:<24} {run.n_iterations:>10d}  {summary.termination_reason:<24} "
            f"{design:<28} {summary.recomputed_objective:>12.4g} {distance} {feasible:>11}",
            flush=True,
        )


def _plot_run(axes: Axes, x: FloatArray, y: FloatArray, index: int, label: str, gid: str) -> Line2D:
    """Draw the line of run ``index`` with its color, marker, and line style.

    Parameters
    ----------
    axes : Axes
        Axes that receive the line.
    x, y : FloatArray
        Coordinates of the line points, equal lengths.
    index : int
        Zero-based run index in method order.
    label : str
        Legend text, the method name.
    gid : str
        Artist identifier.

    Returns
    -------
    Line2D
        The drawn line: the item color of the run (a light item color is drawn darker as a
        line, with a darker marker edge), the marker ``_MARKERS[index % 5]`` of size 5, the line
        width 1.5, and a solid line, dashed from the fifth run.

    Notes
    -----
    The fifth and later runs repeat the four item colors, so their dashed line and their marker
    shape keep them apart. Cyan and yellow are light, so a thin line in these colors would fade
    on white; the history lines of the point views draw them darker in the same way.
    """
    color = item_color(index)
    light = is_light_color(color)
    (line,) = axes.plot(
        x,
        y,
        color=darker_color(color, 0.8) if light else color,
        marker=_MARKERS[index % len(_MARKERS)],
        markersize=5,
        markerfacecolor=color,
        markeredgecolor=darker_color(color, 0.6) if light else color,
        linewidth=1.5,
        linestyle="--" if index >= 4 else "-",
        label=label,
        gid=gid,
    )
    return line


def plot_point_lesson(
    lesson: PointLesson, summaries: Sequence[PointRunSummary]
) -> tuple[Figure, Figure]:
    """Draw the search paths and the objective errors of the checked runs of a lesson.

    The function creates two pyplot figures in the figure style of the library views. It never
    shows or saves them. Wrap the call in ``matplotlib.pyplot.ioff()`` so that no window opens
    before the caller's show step.

    Parameters
    ----------
    lesson : PointLesson
        Two-variable lesson with finite bounds.
    summaries : Sequence[PointRunSummary]
        At least one check, in method order. Run ``i`` takes the item color ``i``.

    Returns
    -------
    path_figure : Figure
        Objective contours over the bounds at :data:`LESSON_CONTOUR_LEVELS`, the zero level of
        every inequality and equality (labels and styles of ``plot_constraint_boundaries_2d``,
        identifier ``"constraint-boundary"``), the path of each run (identifier
        ``"search-path-<i>"``), and the analytical minima above the paths (identifier
        ``"analytical-minima"``). The legend lies outside the axes on the right. Figure label
        ``"<lesson name> search paths"``.
    error_figure : Figure
        ``|f - f*|`` of each path row over its iteration number on a logarithmic axis
        (identifier ``"objective-error-<i>"``). The line data keep exact zeros; the axis masks
        them, and a note (identifier ``"zero-error-note"``) says so when one occurs. Figure
        label ``"<lesson name> objective error"``.

    Raises
    ------
    ValueError
        If the problem does not have two design variables or finite bounds, or ``summaries``
        is empty.

    Notes
    -----
    The contours call the objective on the 201 by 201 grid of
    ``plot_point_optimization_contour_2d``. A constrained lesson also evaluates its constraints
    once on a 201 by 201 grid (40 401 rows). These evaluations are outside every solver count.
    Every inequality and every equality gets its own boundary line, with the colors and line
    styles of ``plot_constraint_boundaries_2d``. A figure that fails to draw is closed before
    the error propagates.
    """
    problem = lesson.problem
    bounds = problem.bounds
    if bounds.dimension != 2:
        raise ValueError("plot_point_lesson needs a problem with two design variables.")
    if not (np.all(np.isfinite(bounds.lower)) and np.all(np.isfinite(bounds.upper))):
        raise ValueError("plot_point_lesson needs finite bounds.")
    if not summaries:
        raise ValueError("plot_point_lesson needs at least one summary.")
    figures: list[Figure] = []
    try:
        with plt.rc_context(figure_style()):
            path_figure = plt.figure()
            figures.append(path_figure)
            axes = path_figure.subplots()
            plot_point_optimization_contour_2d(
                problem.objective,
                bounds,
                ax=axes,
                contour_levels=LESSON_CONTOUR_LEVELS,
                show_colorbar=False,
            )
            # The contour lines have no legend entry of their own, so a proxy line keys them.
            handles: list[Artist] = [
                Line2D([], [], color=FIELD_LINE_COLOR, linewidth=0.8, label="objective contours")
            ]
            if problem.constraints is not None or problem.linear_constraints is not None:
                x_grid, y_grid = np.meshgrid(
                    np.linspace(bounds.lower[0], bounds.upper[0], _GRID_POINTS),
                    np.linspace(bounds.lower[1], bounds.upper[1], _GRID_POINTS),
                )
                values = problem.evaluate_constraints(
                    np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
                )
                inequality, equality = plot_constraint_boundaries_2d(
                    axes, x_grid, y_grid, values.inequality, values.equality
                )
                for boundary in (*inequality, *equality):
                    boundary.set_gid("constraint-boundary")
                    # A contour set cannot be a legend handle; its own symbol keys it.
                    symbol = boundary.legend_elements()[0][0]
                    symbol.set_label(boundary.get_label())
                    handles.append(symbol)
            (minima,) = axes.plot(
                lesson.reference_points[:, 0],
                lesson.reference_points[:, 1],
                linestyle="none",
                marker="*",
                markersize=14,
                color=NEUTRAL_COLOR,
                markeredgecolor="white",
                label="analytical minimum",
                gid="analytical-minima",
                # Above the paths, which often end on a minimum.
                zorder=3,
            )
            handles.append(minima)
            for index, summary in enumerate(summaries):
                handles.append(
                    _plot_run(
                        axes,
                        summary.run.path[:, 0],
                        summary.run.path[:, 1],
                        index,
                        summary.run.method,
                        f"search-path-{index}",
                    )
                )
            axes.set_title("Search paths on objective contours")
            axes.set_xlabel("$x_{1}$")
            axes.set_ylabel("$x_{2}$")
            # A figure legend outside the axes gets its room from the constrained layout; an
            # axes legend placed outside an equal-aspect axes would be cut off.
            path_figure.legend(handles=handles, loc="outside right upper")
            path_figure.set_label(f"{lesson.name} search paths")

            error_figure = plt.figure()
            figures.append(error_figure)
            axes = error_figure.subplots()
            exact_zero = False
            for index, summary in enumerate(summaries):
                errors = np.abs(summary.run.path_objectives - lesson.reference_objective)
                exact_zero = exact_zero or bool(np.any(errors == 0.0))
                _plot_run(
                    axes,
                    summary.run.iterations,
                    errors,
                    index,
                    summary.run.method,
                    f"objective-error-{index}",
                )
            # A logarithmic axis cannot show zero; masking leaves those points out.
            axes.set_yscale("log", nonpositive="mask")
            if exact_zero:
                axes.text(
                    0.02,
                    0.02,
                    "An exact zero error has no logarithm and is not drawn.",
                    transform=axes.transAxes,
                    fontsize=9,
                    color=NEUTRAL_COLOR,
                    gid="zero-error-note",
                )
            axes.grid(True)
            axes.set_xlabel("iteration")
            axes.set_ylabel("$|f - f^{*}|$")
            axes.set_title("Objective error of the best design")
            axes.legend(loc="upper right")
            error_figure.set_label(f"{lesson.name} objective error")
    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise
    return path_figure, error_figure


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PointLessonResult(ImmutableArrayRecord):
    """Store the checked runs of one comparison lesson.

    Attributes
    ----------
    lesson : PointLesson
        Problem and analytical minima of the lesson.
    summaries : tuple[PointRunSummary, ...]
        One check per run, in method order. ``summary.run.result`` holds the solver result.
    elapsed_seconds : float
        Nonnegative wall-clock time of the searches and their checks, in seconds, measured with
        ``time.perf_counter``. It depends on the computer and its load.
    """

    lesson: PointLesson
    summaries: tuple[PointRunSummary, ...]
    elapsed_seconds: float


def swarm_order_two_terms(
    inertia: float, cognitive: float, social: float
) -> tuple[float, float] | None:
    """Return the two sides of the order-2 stability test of a particle swarm.

    Parameters
    ----------
    inertia : float
        Finite inertia weight ``w``.
    cognitive : float
        Finite, nonnegative cognitive coefficient ``c1``, at most ``1e150``.
    social : float
        Finite, nonnegative social coefficient ``c2``, at most ``1e150``.

    Returns
    -------
    tuple[float, float] | None
        None when ``|w| >= 1``, outside every stability region. Otherwise ``(left, right)``
        with ``left = (1 + w) * (1 - w**2)``, evaluated as ``(1 - w) * (1 + w)**2``, and
        ``right = (1 + w) * V + (1 - w) * (1 + w - E)**2``, where ``E = (c1 + c2) / 2`` and
        ``V = (c1**2 + c2**2) / 12``. The swarm is order-2 stable exactly when ``left > right``.
        When ``left <= right``, contraction is not guaranteed.

    Raises
    ------
    TypeError
        If an input is not a real number.
    ValueError
        If an input is not finite, or ``cognitive`` or ``social`` is negative or above
        ``1e150``.

    Notes
    -----
    A particle moves by ``v[t+1] = w v[t] + c1 R1 (p - x[t]) + c2 R2 (g - x[t])`` and
    ``x[t+1] = x[t] + v[t+1]``, with independent uniform draws ``R1, R2`` in ``[0, 1]``. The
    stagnation assumption keeps the personal best ``p`` and the swarm best ``g`` fixed and
    ignores velocity clipping and bounds. For a fixed center ``a``, the offset ``y = x - a``
    then follows
    ``y[t+1] = (1 + w - phi[t]) y[t] - w y[t-1] + c1 R1 (p - a) + c2 R2 (g - a)``
    with the random attraction ``phi = c1 R1 + c2 R2``. Its mean ``E`` and variance ``V`` are
    the values above. The last term is a random forcing. When ``p = g``, the center ``a = p``
    removes it, and the recurrence is homogeneous. When ``p`` differs from ``g`` and both
    coefficients are positive, no fixed center removes it. The weighted attractor
    ``a = (c1 p + c2 g) / (c1 + c2)`` then gives the forcing a zero mean.

    The forcing adds constant terms and first-moment terms to the recursions of the moments of
    ``y``. It does not change their eigenvalues, so the same tests hold with and without it.
    The first moment of ``y`` settles at one fixed point from every start exactly when
    ``0 < E < 2 (1 + w)`` and ``|w| < 1``. The first and second moments together settle at one
    fixed point from every start exactly when ``left > right`` for ``-1 < w < 1`` (Poli 2009).
    The order-2 test is the stronger one. The settled spread of the particle is zero when a
    center removes the forcing and positive otherwise.

    When ``left <= right``, the moments do not settle at one fixed point from every start, so
    contraction is not guaranteed. The equality case is an example: ``c1 = c2 = 0`` gives
    ``left = right``, the particle feels no attraction, and it comes to rest at a position that
    depends on its start. The code evaluates ``left`` as ``(1 - w) * (1 + w)**2``, the form of
    the second term of ``right`` at ``E = 0``. Zero coefficients then give two equal floats,
    and the test reports them outside the region. With ``(1 + w) * (1 - w**2)``, rounding puts
    ``left`` above ``right`` for some inertia values, for example ``w = 0.001``.

    For ``c1 = c2 = c`` the test reduces to ``c < 12 (1 - w**2) / (7 - 5 w)``. A test of the sum
    ``c1 + c2 < 24 (1 - w**2) / (7 - 5 w)`` is not correct for ``c1 != c2``: ``w = 0.7298``,
    ``c1 = 0``, ``c2 = 3.3`` passes it, but ``left = 0.8085 < right = 1.5715``, and the spectral
    radius of the second-moment recursion is 1.31, so the spread grows.

    The supported coefficient magnitude is at most ``1e150``. The squares ``c1**2`` and
    ``c2**2``, and so both terms, then stay finite. A coefficient above about ``1.3e154`` has a
    square above the largest float. The bound excludes no stable swarm: ``left > right`` needs
    ``0 < E < 2 (1 + w) < 4``, so a coefficient of 8 or more is always outside the region.

    References
    ----------
    R. Poli, "Mean and variance of the sampling distribution of particle swarm optimizers during
    stagnation", IEEE Transactions on Evolutionary Computation 13(4), 712-721, 2009.
    """
    w = finite_real(inertia, "inertia")
    c1 = finite_real(cognitive, "cognitive")
    c2 = finite_real(social, "social")
    if c1 < 0.0 or c2 < 0.0:
        raise ValueError("cognitive and social must be nonnegative.")
    if c1 > 1e150 or c2 > 1e150:
        raise ValueError(
            "cognitive and social must be at most 1e150, so that their squares stay finite."
        )
    if abs(w) >= 1.0:
        return None
    mean = (c1 + c2) / 2.0
    variance = (c1**2 + c2**2) / 12.0
    left = (1.0 - w) * (1.0 + w) ** 2
    right = (1.0 + w) * variance + (1.0 - w) * (1.0 + w - mean) ** 2
    return left, right


def point_run_record(summary: PointRunSummary) -> dict[str, RunResultsValue]:
    """Return one checked run as a plain mapping for the results file of a lesson.

    The record is the input of ``designoptpy.core.io.write_run_results``, which writes
    ``Results.json``. The function copies values and computes nothing.

    Parameters
    ----------
    summary : PointRunSummary
        Independent check of one run, from :func:`summarize_point_result`.

    Returns
    -------
    dict[str, RunResultsValue]
        A new mapping with thirteen keys. From ``summary.run``: ``method`` (text), ``status``
        (text), ``solver_success`` (Boolean), ``n_iterations`` (count), ``point`` (the
        returned design as a list of floats), and ``objective_value`` (float, NaN when the
        solver returned none). From the summary: ``recomputed_objective`` (float, NaN when no
        callback ran), ``termination_reason`` (text), ``constraint_violation`` (float or
        None), ``feasible`` (Boolean or None), ``useful_completion`` (Boolean),
        ``reference_distance`` (float or None), and ``objective_error`` (float or None).

    Notes
    -----
    ``write_run_results`` writes a NaN as the tag ``{"state": "nonfinite", "value": "nan"}``
    and None as the tag ``{"state": "unavailable"}``. The file therefore keeps a missing
    objective apart from an unavailable check value, and neither reads back as zero.
    """
    run = summary.run
    return {
        "method": run.method,
        "status": run.status,
        "solver_success": run.solver_success,
        "n_iterations": run.n_iterations,
        "point": run.point.tolist(),
        "objective_value": run.objective_value,
        "recomputed_objective": summary.recomputed_objective,
        "termination_reason": summary.termination_reason,
        "constraint_violation": summary.constraint_violation,
        "feasible": summary.feasible,
        "useful_completion": summary.useful_completion,
        "reference_distance": summary.reference_distance,
        "objective_error": summary.objective_error,
    }
