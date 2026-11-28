# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimize one crash design twice, by a quantity and by a score, and check both candidates.

Problem. A vehicle with two energy-absorbing structures hits a rigid wall. The design
variables are the constant compression forces ``F1`` and ``F2`` of the two structures, in
newtons. :func:`engineering_applications.car_crash_2d` returns the remaining energy
``E_rem`` [J], the peak acceleration ``a_max`` [m/s^2], and the deformation order
``F1 - F2`` [N]. A good design meets every performance requirement: ``E_rem <= 0``,
``0 <= a_max <= 313.92 m/s^2``, and ``F1 - F2 <= 0``. The model has no physical feasibility
requirement, so a good design inside the design space is a valid design. The search starts at
``[555000, 355000] N``, a bad design: ``F1 > F2`` violates the force order.

Steps of :func:`run`:

1. Quantity optimization (:func:`designoptpy.point.optimize_quantities_of_interest`):
   minimize the peak acceleration subject to ``E_rem <= 0`` and ``F1 - F2 <= 0``, as
   inequalities on the model responses. The acceleration limit is not a constraint; the
   candidate check decides whether the result is good.
2. Score optimization (:func:`designoptpy.point.optimize_performance_score`): minimize the
   requirement score of the normalized deficits. A good design scores the negative geometric
   mean of its normalized margins; a bad design scores the norm of its violations.
3. Candidate check (:func:`check_candidate`), the same for both candidates and independent
   of the solver: the design must be finite and inside the design space, and a new model
   evaluation must meet every requirement within ``constraint_tolerance``.

Theory. The two objectives can select different designs for the same requirements. Analytic
references: the quantity optimum is ``F1 = F2 = E/(d1 + d2) = 405600 N`` with the peak
acceleration ``202.8 m/s^2``. With ``F1 <= F2`` the objective is ``F2/m``, and the energy
constraint ``F1 + F2 >= E/0.3`` gives the smallest ``F2`` at ``F1 = F2``. The score optimum is
``(405600, 553760) N``, as derived in ``crash_score_landscape.py``; with the default factors
the score is ``-9.51854``.

Normalization. A common factor for all three scales keeps the score order, but a gradient
solver still sees the size of the gradient in its stopping test. The default factors
``[5.3e3, 3.1392, 1.7e4]`` are 1/100 of the factors of ``crash_score_landscape.py``. With the
100 times larger factors, the score gradient at the bad start is below the optimality
tolerance of the solver. The solver then reports convergence at the bad start, and the check
reports the candidate as not valid. The check exists because a convergence signal alone does
not show that a candidate is good.

Solver settings. Both searches use Sequential Least Squares Programming (SLSQP) through
``"scipy-minimize"`` with :data:`BASE_SOLVER_OPTIONS`: the objective tolerance ``ftol=1e-12``
and the absolute finite-difference step ``eps=1.0`` N. SLSQP has no central differences. Its
default step of 1.49e-8 N is near the rounding level of forces of about 5e5 N, and its default
``ftol=1e-6`` tests the absolute objective change and stops too early on this problem.
Tradeoff: these settings suit forces of 1e5 to 1e6 N; other bounds can need other steps. A
separate repair solve of the bad start is not done: SLSQP accepts an infeasible start, because
its merit function includes the constraint violation. The mapped workflows do not return the
best feasible design either; the independent candidate check is the evidence of goodness.

Limits. Both searches are local. A small iteration limit stops a search before convergence,
and the run then reports no useful completion.

Output. A run prints a line for each search and its candidate, the overall signals, and the
elapsed time. A default run records a new ``RESULTS/crash_point_optimization/<timestamp>``
run folder below the current folder with ``Console Output.txt``, the figure
``crash_candidates.png`` (score contours over the design space, the border of good designs,
the start, and both candidates), and last ``Results.json``: the settings after defaults and both
candidate checks in one strict JSON file, whose path the run prints. Then it shows the figure
and waits until the user closes the window. The landscape costs ``landscape_resolution**2``
model rows and is evaluated only when the figure is drawn.
``run(results_folder=None, show_figures=False)`` writes no file and draws no figure. The script
accepts ``--no-save`` and ``--no-show``.

Interactive learning path:

- ``run(max_iterations=10)``: both searches stop at the iteration limit, so
  ``useful_completion`` is false.
- ``run(normalization_factors=(5.3e5, 313.92, 1.7e6))``: the score search converges at the bad
  start, and its candidate is not valid.
- ``run(solver="pattern-search")``: a derivative-free search. The quantity candidate converges
  far from the optimum, a local stop.
"""

from __future__ import annotations

import argparse
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import CallableMapping, DesignEvaluator, coerce_evaluation
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_vector
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.point import (
    MappedOptimizationResult,
    OptimizationStatus,
    describe_solver,
    optimize_performance_score,
    optimize_quantities_of_interest,
)
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.workflow_dispatch import SolverFunction, SolverOptions
from designoptpy.sso import MappingEvaluator, MeasureDeficitOptions

if TYPE_CHECKING or __package__:
    from .engineering_applications import car_crash_2d, car_crash_good_geometry
else:
    from engineering_applications import car_crash_2d, car_crash_good_geometry

if TYPE_CHECKING:
    from matplotlib.figure import Figure

BASE_SOLVER_OPTIONS: Final[ScipyMinimizeOptions] = ScipyMinimizeOptions(
    method="SLSQP", scipy_options={"ftol": 1e-12, "eps": 1.0}
)
"""SLSQP settings of both searches with the default solver: ``ftol=1e-12``, step ``eps=1.0`` N."""


@dataclass(frozen=True, slots=True, eq=False)
class CandidateCheck(ImmutableArrayRecord):
    """Store one optimized crash design and the independent evidence about it.

    Attributes
    ----------
    design : FloatArray, shape (2,)
        Returned design ``[F1, F2]``, in newtons.
    objective : float
        Returned objective: the peak acceleration [m/s^2] or the requirement score.
    status : OptimizationStatus
        Solver result status after the final qualification of the workflow.
    performance_deficit : FloatArray or None, shape (3,)
        Normalized deficits of a new evaluation of the design. ``None`` when the design is
        outside the design space, because the model is not evaluated there.
    inside_design_space : bool
        Whether the design is finite and inside the closed design space.
    good : bool
        Whether every performance deficit is at most the tolerance. False outside the space.
    physically_feasible : bool
        Whether every physical feasibility deficit is at most the tolerance. True inside the
        space for this model, which has no physical feasibility requirement; False outside.
    valid : bool
        ``inside_design_space and good and physically_feasible``.
    converged : bool
        ``result.optimization.converged``: True for the statuses CONVERGED and OPTIMAL.
    useful_completion : bool
        ``converged and valid``.
    """

    design: FloatArray
    objective: float
    status: OptimizationStatus
    performance_deficit: FloatArray | None
    inside_design_space: bool
    good: bool
    physically_feasible: bool
    valid: bool
    converged: bool
    useful_completion: bool


@dataclass(frozen=True, slots=True, eq=False)
class CrashPointOptimizationResult(ImmutableArrayRecord):
    """Store both crash candidates, their checks, and the workflow results.

    Attributes
    ----------
    quantity_candidate, score_candidate : CandidateCheck
        Independent checks of the quantity and the score candidates.
    valid, converged, useful_completion : bool
        Conjunctions of the same fields over both candidates.
    quantity_result, score_result : MappedOptimizationResult
        Workflow results with the solver results and the mapping records.
    solver_options : SolverOptions or None
        Effective options record passed to both searches. ``None`` keeps the defaults of a
        solver other than the default one.
    elapsed_seconds : float
        Time from the start of :func:`run` to the end of both searches and checks, in
        seconds, measured with ``time.perf_counter``. It excludes the figure and its landscape.
    """

    quantity_candidate: CandidateCheck
    score_candidate: CandidateCheck
    valid: bool
    converged: bool
    useful_completion: bool
    quantity_result: MappedOptimizationResult
    score_result: MappedOptimizationResult
    solver_options: SolverOptions | None = field(metadata={"immutable": "opaque"})
    elapsed_seconds: float


def check_candidate(
    result: MappedOptimizationResult,
    evaluator: DesignEvaluator,
    design_space: Box,
    tolerance: float,
) -> CandidateCheck:
    """Check an optimized design independently of the solver that returned it.

    The function tests whether the returned design is finite and inside the closed design
    space. Only then it evaluates the design again and compares every deficit with the
    tolerance.

    Parameters
    ----------
    result : MappedOptimizationResult
        Workflow result whose ``design`` is checked.
    evaluator : DesignEvaluator
        Evaluator of the normalized performance and physical feasibility deficits.
    design_space : Box
        Design space of the search. The test includes its bounds.
    tolerance : float
        Finite nonnegative largest deficit that the check accepts.

    Returns
    -------
    CandidateCheck
        The design, the objective, the status, the deficits, and the five check signals.

    Raises
    ------
    ValueError
        If ``tolerance`` is negative or not finite, or the evaluator result is not a valid
        evaluation.

    Notes
    -----
    A deficit at most zero meets its requirement. The tolerance accepts a small positive
    deficit, as a solver accepts a small constraint violation. The model is evaluated only for
    a finite design inside the bounds. ``converged`` is ``result.optimization.converged``, the
    library property that is true for the statuses CONVERGED and OPTIMAL. A comparison with
    CONVERGED alone would report a solver that certifies optimality with OPTIMAL as a
    budget-like stop. BEST_FEASIBLE_SELECTED, STALLED, a budget stop, and a failed final
    qualification give ``converged=False``.
    """
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a finite real number of at least 0")
    design = np.array(result.design, dtype=np.float64)
    inside = bool(
        np.all(np.isfinite(design))
        and np.all(design >= design_space.lower)
        and np.all(design <= design_space.upper)
    )
    performance_deficit: FloatArray | None = None
    good = physically_feasible = False
    if inside:
        evaluation = coerce_evaluation(evaluator.evaluate(design[None, :]), 1)
        performance_deficit = np.array(evaluation.performance_deficit[0], dtype=np.float64)
        good = bool(np.all(performance_deficit <= tolerance))
        physically_feasible = bool(np.all(evaluation.physical_feasibility_deficit[0] <= tolerance))
    valid = inside and good and physically_feasible
    converged = result.optimization.converged
    return CandidateCheck(
        design=design,
        objective=float(result.objective),
        status=result.optimization.status,
        performance_deficit=performance_deficit,
        inside_design_space=inside,
        good=good,
        physically_feasible=physically_feasible,
        valid=valid,
        converged=converged,
        useful_completion=converged and valid,
    )


def _peak_acceleration(performance: FloatArray, physical: FloatArray) -> FloatArray:
    """Return the objective of the quantity search: the peak acceleration of each design.

    Parameters
    ----------
    performance : FloatArray, shape (n, 3)
        Crash responses: remaining energy [J], peak acceleration [m/s^2], and order [N].
    physical : FloatArray, shape (n, 0)
        Physical feasibility responses; the crash model has none.

    Returns
    -------
    FloatArray, shape (n,)
        Peak acceleration in metres per second squared.
    """
    return performance[:, 1]


def _energy_and_order(performance: FloatArray, physical: FloatArray) -> FloatArray:
    """Return the inequality constraints ``c(x) <= 0`` of the quantity search.

    Parameters
    ----------
    performance : FloatArray, shape (n, 3)
        Crash responses: remaining energy [J], peak acceleration [m/s^2], and order [N].
    physical : FloatArray, shape (n, 0)
        Physical feasibility responses; the crash model has none.

    Returns
    -------
    FloatArray, shape (n, 2)
        Remaining energy [J] and deformation order ``F1 - F2`` [N]. Both must be at most zero.
    """
    return performance[:, [0, 2]]


def _finite_vector(value: ArrayLike, size: int, name: str) -> FloatArray:
    """Return a finite real vector of a given length, or raise an error that names the keyword.

    Parameters
    ----------
    value : array_like
        Candidate vector.
    size : int
        Required number of entries.
    name : str
        Keyword name for the error message.

    Returns
    -------
    FloatArray, shape (size,)
        The entries as a new float64 vector.

    Raises
    ------
    ValueError
        If the value is not a real vector with ``size`` finite entries.
    """
    vector = as_vector(value, name=name)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with {size} entries")
    return np.array(vector, dtype=np.float64)


def _nonnegative_real(value: object, name: str) -> float:
    """Return a finite nonnegative real number, or raise an error that names the keyword.

    Parameters
    ----------
    value : object
        Candidate real number.
    name : str
        Keyword name for the error message.

    Returns
    -------
    float
        The value as a built-in float.

    Raises
    ------
    TypeError
        If the value is a Boolean or not a real number.
    ValueError
        If the value is negative or not finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number of at least 0")
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite real number of at least 0")
    return number


def _flag(value: object, name: str) -> bool:
    """Return a Boolean keyword, or raise ``TypeError`` that names it.

    Parameters
    ----------
    value : object
        Candidate truth value.
    name : str
        Keyword name for the error message.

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


def _effective_solver_options(
    solver: str | SolverFunction,
    solver_options: SolverOptions | None,
    max_iterations: int | None,
) -> SolverOptions | None:
    """Return the options record of both searches after the lesson rules.

    Parameters
    ----------
    solver : str or SolverFunction
        Bundled solver name or a solver function.
    solver_options : SolverOptions or None
        Options record of the solver, or None.
    max_iterations : int or None
        Nonnegative iteration limit of the default solver options, or None.

    Returns
    -------
    SolverOptions or None
        :data:`BASE_SOLVER_OPTIONS`, with ``"maxiter"`` added for a given ``max_iterations``,
        when the default solver runs without explicit options. Otherwise ``solver_options``
        unchanged.

    Raises
    ------
    TypeError
        If a solver name is not text, a solver is neither a name nor callable, or
        ``solver_options`` does not fit a named solver.
    ValueError
        If a solver name is unknown, or ``max_iterations`` is given together with another
        solver or with explicit options.
    """
    if isinstance(solver, str):
        # The registry lookup rejects an unknown name; its options class checks the record.
        options_type = describe_solver(solver).load()[1]
        if (
            solver_options is not None
            and options_type is not None
            and not isinstance(solver_options, options_type)
        ):
            raise TypeError(f"solver_options must be {options_type.__name__} for {solver!r}")
        default_solver = solver.casefold().replace("_", "-") == "scipy-minimize"
    elif callable(solver):
        default_solver = False
    else:
        raise TypeError("solver must be a bundled solver name or a solver function")
    if default_solver and solver_options is None:
        if max_iterations is None:
            return BASE_SOLVER_OPTIONS
        return replace(
            BASE_SOLVER_OPTIONS,
            scipy_options={**BASE_SOLVER_OPTIONS.scipy_options, "maxiter": max_iterations},
        )
    if max_iterations is not None:
        # Options records of the solvers have no common iteration field.
        raise ValueError(
            "max_iterations applies only to the default solver options; "
            "set the iteration limit in solver_options"
        )
    return solver_options


def run(
    *,
    system_parameters: ArrayLike = (2000.0, 0.3, 0.3, 15.6),
    design_space_lower: ArrayLike = (1e5, 1e5),
    design_space_upper: ArrayLike = (1e6, 1e6),
    initial_design: ArrayLike = (5.55e5, 3.55e5),
    maximum_acceleration: float = 32.0 * 9.81,
    normalization_factors: ArrayLike = (5.3e3, 3.1392, 1.7e4),
    solver: str | SolverFunction = "scipy-minimize",
    solver_options: SolverOptions | None = None,
    max_iterations: int | None = None,
    constraint_tolerance: float = 1e-6,
    landscape_resolution: int = 101,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CrashPointOptimizationResult:
    """Optimize the crash design by peak acceleration and by score, and check both candidates.

    The function runs the quantity and the score searches from the same start, checks each
    candidate independently, and prints each result as it occurs. The module docstring states
    the problem, the steps, the theory, and the solver settings.

    Parameters
    ----------
    system_parameters : array_like of shape (4,), default=(2000.0, 0.3, 0.3, 15.6)
        ``[m, d1, d2, v0]`` in kilograms, metres, metres, and metres per second. Mass and both
        strokes must be positive and the speed nonnegative, all finite.
    design_space_lower, design_space_upper : array_like of shape (2,)
        Bounds of the force design space ``[F1, F2]``, in newtons; the defaults are
        ``(1e5, 1e5)`` and ``(1e6, 1e6)``. Finite, with ``0 <= lower < upper`` in both
        coordinates, because the model rejects negative forces.
    initial_design : array_like of shape (2,), default=(5.55e5, 3.55e5)
        Start design ``[F1, F2]`` in newtons, inside the closed design space. The default is
        a bad design.
    maximum_acceleration : float, default=32*9.81
        Positive finite peak-acceleration limit, in metres per second squared. It must
        permit a force that absorbs the kinetic energy, or the good region is empty.
    normalization_factors : array_like of shape (3,), default=(5.3e3, 3.1392, 1.7e4)
        Positive finite divisors of the energy [J], acceleration [m/s^2], and order [N]
        margins of the score.
    solver : str or SolverFunction, default="scipy-minimize"
        Bundled point solver name of :func:`designoptpy.point.solve`, or a solver function.
    solver_options : SolverOptions or None, default=None
        Options record of the solver. ``None`` with the default solver selects
        :data:`BASE_SOLVER_OPTIONS`; ``None`` with another solver keeps its defaults. A
        record for a named solver must be an instance of its options class.
    max_iterations : int or None, default=None
        Nonnegative iteration limit, added as ``"maxiter"`` to :data:`BASE_SOLVER_OPTIONS`.
        ``None`` keeps the solver limit. Zero returns the start. It applies only to the
        default solver without explicit ``solver_options``.
    constraint_tolerance : float, default=1e-6
        Finite nonnegative largest normalized deficit that the candidate check accepts. It
        does not change the searches.
    landscape_resolution : int, default=101
        Grid points per force axis of the score landscape of the figure, in ``[2, 500]``. The
        landscape costs ``landscape_resolution**2`` model rows; a contour plot needs at least
        a 2 x 2 grid.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/crash_point_optimization/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder holds
        ``Console Output.txt``, ``crash_candidates.png``, and last ``Results.json`` with the
        settings and both candidate checks. The file holds no options record:
        ``base_solver_options`` is true when the default solver ran without explicit
        ``solver_options``, also with ``max_iterations``, which the file records apart. None
        writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    CrashPointOptimizationResult
        Both candidate checks, the overall signals, both workflow results, the effective
        solver options, and the elapsed time.

    Raises
    ------
    TypeError
        If a count is not an integer, a solver or its options have the wrong type, or a
        figure option is not a Boolean.
    ValueError
        If a keyword is outside its domain, the solver name is unknown, or ``max_iterations``
        is given with another solver or explicit options. The checks run before the run
        folder is created, so an invalid call writes no file.

    Notes
    -----
    With ``results_folder=None`` and both figure options false, no figure and no landscape
    are computed. A figure that fails to draw or save is closed before the error propagates.
    """
    started = time.perf_counter()
    # Check every input before the run folder exists, so an invalid call creates no folder.
    # The analytic geometry also checks the parameters and the limit.
    geometry = car_crash_good_geometry(system_parameters, maximum_acceleration)
    parameters = np.array(as_vector(system_parameters, name="system_parameters"), dtype=float)
    lower = _finite_vector(design_space_lower, 2, "design_space_lower")
    upper = _finite_vector(design_space_upper, 2, "design_space_upper")
    if np.any(lower < 0.0) or np.any(lower >= upper):
        raise ValueError(
            "design_space_lower and design_space_upper must satisfy 0 <= lower < upper"
        )
    start = _finite_vector(initial_design, 2, "initial_design")
    if np.any(start < lower) or np.any(start > upper):
        raise ValueError("initial_design must lie inside the closed design space")
    factors = _finite_vector(normalization_factors, 3, "normalization_factors")
    if np.any(factors <= 0.0):
        raise ValueError("normalization_factors must be a positive finite vector with 3 entries")
    if max_iterations is not None:
        max_iterations = validate_integer(max_iterations, "max_iterations", minimum=0)
    constraint_tolerance = _nonnegative_real(constraint_tolerance, "constraint_tolerance")
    landscape_resolution = validate_integer(landscape_resolution, "landscape_resolution", minimum=2)
    if landscape_resolution > 500:
        raise ValueError("landscape_resolution must be an integer in [2, 500]")
    options = _effective_solver_options(solver, solver_options, max_iterations)
    show_figures = _flag(show_figures, "show_figures")
    keep_figures = _flag(keep_figures, "keep_figures")
    design_space = Box(lower, upper)

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("crash_point_optimization", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        mapping = CallableMapping(car_crash_2d, parameters=parameters, parameter_mode="single")
        evaluator = MappingEvaluator(
            mapping,
            performance_lower=np.array([-np.inf, 0.0, -np.inf]),
            performance_upper=np.array([0.0, float(maximum_acceleration), 0.0]),
            performance_deficit_options=MeasureDeficitOptions(normalization_factor=factors),
        )

        # Step 1: quantity optimization on the raw responses.
        print(
            "Quantity optimization: minimize the peak acceleration subject to the energy and "
            "force-order constraints.",
            flush=True,
        )
        quantity_result = optimize_quantities_of_interest(
            mapping,
            start,
            lower,
            upper,
            _peak_acceleration,
            inequality=_energy_and_order,
            solver=solver,
            options=options,
        )
        # Step 3 for the first candidate: the independent check.
        quantity = check_candidate(quantity_result, evaluator, design_space, constraint_tolerance)
        print(
            f"Quantity candidate: F1 = {quantity.design[0]:.4g} N, "
            f"F2 = {quantity.design[1]:.4g} N, "
            f"peak acceleration {quantity.objective:.4g} m/s^2; valid {quantity.valid}, "
            f"converged {quantity.converged} (status {quantity.status.value}, "
            f"{quantity_result.optimization.n_iterations} iterations, "
            f"{quantity_result.number_of_evaluations} model rows).",
            flush=True,
        )

        # Step 2: score optimization on the normalized deficits, with unit weights.
        print(
            "Score optimization: minimize the requirement score of the normalized deficits.",
            flush=True,
        )
        score_result = optimize_performance_score(
            evaluator,
            start,
            lower,
            upper,
            performance_weight=1.0,
            physical_feasibility_weight=1.0,
            solver=solver,
            options=options,
        )
        score = check_candidate(score_result, evaluator, design_space, constraint_tolerance)
        print(
            f"Score candidate: F1 = {score.design[0]:.4g} N, F2 = {score.design[1]:.4g} N, "
            f"score {score.objective:.4g}; valid {score.valid}, converged {score.converged} "
            f"(status {score.status.value}, {score_result.optimization.n_iterations} iterations, "
            f"{score_result.number_of_evaluations} model rows).",
            flush=True,
        )
        valid = quantity.valid and score.valid
        converged = quantity.converged and score.converged
        useful_completion = quantity.useful_completion and score.useful_completion
        print(
            f"Both candidates valid: {valid}; both converged: {converged}; "
            f"useful completion: {useful_completion}.",
            flush=True,
        )
        elapsed_seconds = time.perf_counter() - started
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)

        # The figure and its landscape are computed only when the figure is saved, shown, or
        # kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the score function load only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.colors import CenteredNorm

            from designoptpy.core import deficit_to_label_score
            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import (
                BAD_COLOR,
                GOOD_COLOR,
                SIGNED_COLORMAP,
                figure_size,
                figure_style,
                item_color,
            )

            grid_f1, grid_f2 = np.meshgrid(
                np.linspace(lower[0], upper[0], landscape_resolution),
                np.linspace(lower[1], upper[1], landscape_resolution),
            )
            landscape = evaluator.evaluate(np.column_stack((grid_f1.ravel(), grid_f2.ravel())))
            _, landscape_scores = deficit_to_label_score(landscape.performance_deficit)
            start_is_good = bool(
                np.all(evaluator.evaluate(start[None, :]).performance_deficit <= 0)
            )
            with plt.ioff(), plt.rc_context(figure_style()):
                figure = plt.figure(figsize=figure_size("landscape"))
                figures.append(figure)
                try:
                    axes = figure.subplots()
                    # The score is signed: at most zero for good designs, above zero for bad
                    # ones. The signed map shows the sign by hue (blue below zero, purple
                    # above) with limits symmetric about zero, and it holds no green or red,
                    # which mean good and bad designs in every figure.
                    contours = axes.contour(
                        grid_f1,
                        grid_f2,
                        landscape_scores.reshape(grid_f1.shape),
                        levels=20,
                        cmap=SIGNED_COLORMAP,
                        norm=CenteredNorm(vcenter=0.0),
                    )
                    figure.colorbar(contours, ax=axes, label="performance score")
                    # Green marks only the border of good designs.
                    axes.plot(
                        geometry.polygon[:, 0],
                        geometry.polygon[:, 1],
                        color=GOOD_COLOR,
                        label="border of good designs",
                    )
                    # The marker shape repeats the color cue: a cross for a bad start.
                    axes.plot(
                        start[0],
                        start[1],
                        linestyle="none",
                        marker="o" if start_is_good else "x",
                        markersize=9,
                        markeredgewidth=2.0,
                        color=GOOD_COLOR if start_is_good else BAD_COLOR,
                        label=(
                            "initial design (good design)"
                            if start_is_good
                            else "initial design (bad design)"
                        ),
                    )
                    axes.plot(
                        quantity.design[0],
                        quantity.design[1],
                        linestyle="none",
                        marker="o",
                        markersize=8,
                        color=item_color(0),
                        label="quantity candidate",
                    )
                    axes.plot(
                        score.design[0],
                        score.design[1],
                        linestyle="none",
                        marker="D",
                        markersize=7,
                        color=item_color(3),
                        label="score candidate",
                    )
                    axes.set_xlabel("$F_{1}$ [N]")
                    axes.set_ylabel("$F_{2}$ [N]")
                    figure.legend(loc="outside upper center", ncols=2, frameon=False)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "crash_candidates.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise

        # The results file is the last result file of a saved run. An options record has no
        # JSON form, so the file states where the options came from instead.
        if archive is not None and archive.path is not None:
            results_path = write_run_results(
                archive.path,
                run_name="crash_point_optimization",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "system_parameters": parameters.tolist(),
                    "design_space_lower": lower.tolist(),
                    "design_space_upper": upper.tolist(),
                    "initial_design": start.tolist(),
                    "maximum_acceleration": float(maximum_acceleration),
                    "normalization_factors": factors.tolist(),
                    # A solver function has no name to record.
                    "solver": solver if isinstance(solver, str) else None,
                    # Without explicit solver_options, _effective_solver_options returns a
                    # record only when it selects BASE_SOLVER_OPTIONS (with or without the
                    # added max_iterations); every other case passes solver_options through.
                    "base_solver_options": solver_options is None and options is not None,
                    "max_iterations": max_iterations,
                    "constraint_tolerance": constraint_tolerance,
                    "landscape_resolution": landscape_resolution,
                },
                results={
                    **{
                        name: {
                            "design": check.design.tolist(),
                            "objective": check.objective,
                            "status": check.status.value,
                            "iterations": search.optimization.n_iterations,
                            "model_rows": search.number_of_evaluations,
                            "performance_deficit": (
                                None
                                if check.performance_deficit is None
                                else check.performance_deficit.tolist()
                            ),
                            "inside_design_space": check.inside_design_space,
                            "good": check.good,
                            "physically_feasible": check.physically_feasible,
                            "valid": check.valid,
                            "converged": check.converged,
                            "useful_completion": check.useful_completion,
                        }
                        for name, check, search in (
                            ("quantity_candidate", quantity, quantity_result),
                            ("score_candidate", score, score_result),
                        )
                    },
                    "valid": valid,
                    "converged": converged,
                    "useful_completion": useful_completion,
                },
            )
            print(f"Results: {results_path}", flush=True)
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return CrashPointOptimizationResult(
        quantity_candidate=quantity,
        score_candidate=score,
        valid=valid,
        converged=converged,
        useful_completion=useful_completion,
        quantity_result=quantity_result,
        score_result=score_result,
        solver_options=options,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Optimize the two-variable car crash by peak acceleration and by score, check both "
            "candidates, record the run below RESULTS in the current folder, and show the figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers; display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
