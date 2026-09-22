"""Typed adapters to SciPy optimization backends.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from scipy.optimize import Bounds as ScipyBounds
from scipy.optimize import NonlinearConstraint, minimize
from scipy.optimize import differential_evolution as scipy_de

from designopt.point._accounting import account_evaluations
from designopt.point.problem import FloatArray, OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@runtime_checkable
class _IntermediateResult(Protocol):
    """Structural type used by SciPy's rich-result callbacks."""

    x: FloatArray
    fun: float


@account_evaluations
def scipy_minimize(
    problem: OptimizationProblem,
    *,
    method: str = "SLSQP",
    options: dict[str, Any] | None = None,
) -> OptimizationResult:
    """Run ``scipy.optimize.minimize`` through the unified result contract.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    method : str
        SciPy minimization algorithm, such as ``"SLSQP"`` or ``"trust-constr"``.
    options : dict[str, Any] | None
        Keyword controls forwarded to :func:`scipy.optimize.minimize`; an empty
        mapping is used when omitted.

    Returns
    -------
    OptimizationResult
        Final design and objective, translated SciPy termination status,
        evaluation counts, and callback iteration history.

    """

    problem.require_continuous("scipy_minimize")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("SciPy local minimization requires one initial point.")
    initial = problem.initial_design[0].copy()
    initial_objective_value = _single_objective(problem, initial)
    history: list[IterationRecord] = []

    def callback(intermediate: object, state: object | None = None) -> None:
        """Record the optimizer's current intermediate state.

        Parameters
        ----------
        intermediate : object
            Current SciPy iterate, provided either as an array-like design vector
            or as a rich result exposing ``point`` and ``objective_value``.
        """
        if state is not None:
            intermediate = state
        if hasattr(intermediate, "x") and hasattr(intermediate, "fun"):
            intermediate = cast(_IntermediateResult, intermediate)
            point = np.asarray(intermediate.x, dtype=np.float64)
            value = float(intermediate.fun)
        else:
            point = np.asarray(intermediate, dtype=np.float64)
            value = _single_objective(problem, point)
        history.append(
            IterationRecord(iteration=len(history) + 1, point=point.copy(), objective_value=value)
        )

    scipy_constraints: tuple[NonlinearConstraint, ...] = ()
    if problem.constraints is not None:
        initial_constraints = problem.constraints.evaluate(initial)
        entries: list[NonlinearConstraint] = []
        if initial_constraints.inequality.shape[1]:
            entries.append(
                NonlinearConstraint(
                    lambda point: problem.constraints.evaluate(point).inequality.reshape(-1),
                    -np.inf,
                    0.0,
                )
            )
        if initial_constraints.equality.shape[1]:
            entries.append(
                NonlinearConstraint(
                    lambda point: problem.constraints.evaluate(point).equality.reshape(-1),
                    0.0,
                    0.0,
                )
            )
        scipy_constraints = tuple(entries)
    result = minimize(
        lambda point: _single_objective(problem, point),
        initial,
        method=method,
        bounds=ScipyBounds(problem.bounds.lower, problem.bounds.upper),
        constraints=scipy_constraints,
        callback=callback,
        options=options,
    )
    point = np.asarray(result.x, dtype=np.float64)
    value = float(result.fun)
    status = _scipy_status(method, int(getattr(result, "status", -1)), bool(result.success))
    feasible = problem.constraints is None or bool(
        problem.constraints.evaluate(point).feasible(problem.constraints.tolerance)[0]
    )
    if not feasible:
        status = OptimizationStatus.INFEASIBLE
    return OptimizationResult(
        problem=problem,
        point=point,
        objective_value=value,
        status=status,
        success=bool(result.success) and feasible,
        message=str(result.message),
        n_iterations=int(getattr(result, "nit", len(history))),
        counts=EvaluationCounts(),
        initial_point=initial,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
    )


@account_evaluations
def scipy_differential_evolution(
    problem: OptimizationProblem,
    *,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
) -> OptimizationResult:
    """Run SciPy differential evolution through the unified result contract.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    seed : int | None
        Seed or random generator controlling reproducible sampling.
    options : dict[str, Any] | None
        Keyword controls forwarded to
        :func:`scipy.optimize.differential_evolution`; an empty mapping is used
        when omitted.

    Returns
    -------
    OptimizationResult
        Best population design and objective, translated SciPy termination
        status, evaluation counts, and generation history.

    """

    keyword_options = {} if options is None else dict(options)
    history: list[IterationRecord] = []

    def callback(intermediate_result: _IntermediateResult) -> bool:
        """Record the optimizer's current intermediate state.

        Parameters
        ----------
        intermediate_result : _IntermediateResult
            Current SciPy result exposing the best design in ``point`` and its
            objective value in ``objective_value``.

        Returns
        -------
        bool
            Always ``False`` so SciPy continues the differential-evolution run.

        """
        point = np.asarray(intermediate_result.x, dtype=np.float64)
        value = float(intermediate_result.fun)
        history.append(
            IterationRecord(iteration=len(history) + 1, point=point.copy(), objective_value=value)
        )
        return False

    scipy_constraints: tuple[NonlinearConstraint, ...] = ()
    if problem.constraints is not None:
        initial_constraints = problem.constraints.evaluate(problem.initial_design[0])
        entries: list[NonlinearConstraint] = []
        if initial_constraints.inequality.shape[1]:
            entries.append(
                NonlinearConstraint(
                    lambda point: problem.constraints.evaluate(point).inequality.reshape(-1),
                    -np.inf,
                    0.0,
                )
            )
        if initial_constraints.equality.shape[1]:
            entries.append(
                NonlinearConstraint(
                    lambda point: problem.constraints.evaluate(point).equality.reshape(-1),
                    0.0,
                    0.0,
                )
            )
        scipy_constraints = tuple(entries)
    integrality = np.zeros(problem.bounds.dimension, dtype=bool)
    integrality[problem.integer_variables] = True
    result = scipy_de(
        lambda point: _single_objective(problem, point),
        list(zip(problem.bounds.lower, problem.bounds.upper, strict=True)),
        x0=problem.project(problem.initial_design[0])[0],
        seed=seed,
        callback=callback,
        constraints=scipy_constraints,
        integrality=integrality,
        **keyword_options,
    )
    point = np.asarray(result.x, dtype=np.float64)
    initial_objective_value = _single_objective(problem, problem.initial_design[0])
    feasible = problem.constraints is None or bool(
        problem.constraints.evaluate(point).feasible(problem.constraints.tolerance)[0]
    )
    status = OptimizationStatus.CONVERGED if result.success else OptimizationStatus.STOPPED
    if not feasible:
        status = OptimizationStatus.INFEASIBLE
    elif not result.success and int(getattr(result, "nit", 0)) >= keyword_options.get(
        "maxiter", 1000
    ):
        status = OptimizationStatus.MAX_ITERATIONS
    return OptimizationResult(
        problem=problem,
        point=point,
        objective_value=float(result.fun),
        status=status,
        success=bool(result.success) and feasible,
        message=str(result.message),
        n_iterations=int(getattr(result, "nit", len(history))),
        counts=EvaluationCounts(),
        initial_point=problem.initial_design[0].copy(),
        initial_objective_value=initial_objective_value,
        history=tuple(history),
    )


def _single_objective(problem: OptimizationProblem, point: FloatArray) -> float:
    """Return the sole scalar objective value and reject vector objectives."""
    value = np.asarray(problem.objective(np.asarray(point).reshape(1, -1)), dtype=np.float64)
    if value.size != 1:
        raise ValueError("SciPy adapters require a scalar objective.")
    return float(value.reshape(-1)[0])


def _scipy_status(method: str, code: int, success: bool) -> OptimizationStatus:
    """Translate backend numeric termination codes without matching message prose."""
    if success:
        return OptimizationStatus.CONVERGED
    known = {
        "slsqp": {
            9: OptimizationStatus.MAX_ITERATIONS,
            4: OptimizationStatus.INFEASIBLE,
            5: OptimizationStatus.NUMERICAL_ERROR,
            6: OptimizationStatus.NUMERICAL_ERROR,
            7: OptimizationStatus.NUMERICAL_ERROR,
            8: OptimizationStatus.NO_FEASIBLE_STEP,
        },
        "trust-constr": {0: OptimizationStatus.MAX_ITERATIONS, 4: OptimizationStatus.INFEASIBLE},
        "bfgs": {
            1: OptimizationStatus.MAX_ITERATIONS,
            2: OptimizationStatus.NUMERICAL_ERROR,
            3: OptimizationStatus.NUMERICAL_ERROR,
        },
        "l-bfgs-b": {1: OptimizationStatus.MAX_ITERATIONS, 2: OptimizationStatus.NUMERICAL_ERROR},
    }
    return known.get(method.casefold(), {}).get(code, OptimizationStatus.STOPPED)
