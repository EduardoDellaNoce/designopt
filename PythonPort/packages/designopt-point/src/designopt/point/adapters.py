"""Call SciPy solvers and return common DesignOpt result records.

Translate bounds, constraints, termination codes, and derivative counts at the solver
interface.
Keep solver diagnostics separate so unavailable callback evidence remains explicit. Converting
inputs and results between these interfaces makes each wrapper an adapter.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from scipy.optimize import Bounds as ScipyBounds
from scipy.optimize import NonlinearConstraint, minimize
from scipy.optimize import differential_evolution as scipy_de

from designopt.point._accounting import account_evaluations
from designopt.point.problem import FloatArray, OptimizationProblem, _as_real_array
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@runtime_checkable
class _IntermediateResult(Protocol):
    """Describe the fields supplied by SciPy intermediate-result callbacks.

    Describe an intermediate design x and scalar objective fun without requiring a concrete SciPy
    result class. The adapter reads these fields from any compatible callback result object.

    This Protocol describes the required x and fun attributes. Compatible result classes can
    supply them without inheritance. Compatibility based on required attributes is structural
    typing.
    """

    x: FloatArray
    fun: float


@account_evaluations
def scipy_minimize(
    problem: OptimizationProblem,
    *,
    method: str = "SLSQP",
    options: dict[str, Any] | None = None,
    gradient: Callable[[FloatArray], FloatArray] | None = None,
    hessian: Callable[[FloatArray], FloatArray] | None = None,
    history_limit: int | None = None,
    retain_backend_result: bool = True,
) -> OptimizationResult:
    """Run ``scipy.optimize.minimize`` through the common result rules.

    Require one continuous starting design and a method that supports the supplied bounds and
    constraints.
    Convert DesignOpt residual output groups to SciPy constraints, then translate the SciPy result
    to
    common result fields.

    An adapter converts inputs and results between two interfaces.
    Here, analytic derivatives come from supplied formulas, instead of finite differences.
    SciPy njev and nhev report gradient and Hessian evaluation counts.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    method : str
        SciPy minimization algorithm. ``"SLSQP"`` selects Sequential Least Squares
        Programming. ``"trust-constr"`` selects the constrained trust-region method.
    options : dict[str, Any] | None
        Keyword controls forwarded to :func:`scipy.optimize.minimize`; an empty
        mapping is used when omitted.
    gradient : Callable | None
        Analytic gradient taking one design vector and returning shape
        ``(n_dimensions,)``. Counts record actual analytic boundary calls.
    hessian : Callable | None
        Analytic Hessian returning shape ``(n_dimensions, n_dimensions)``.
        Counts record actual analytic boundary calls. Without analytic callbacks,
        counts use the solver's njev/nhev or None when unavailable.
    retain_backend_result : bool
        Retain the SciPy OptimizeResult with solver-specific diagnostics.
    history_limit : int | None
        Optional nonnegative cap on retained callback iterations; counters
        and n_iterations include all completed work.

    Returns
    -------
    OptimizationResult
        Final design and objective, translated SciPy termination status,
        evaluation counts, and callback iteration history.
    """

    problem.require_continuous("scipy_minimize")
    _validate_history_limit(history_limit)
    if not isinstance(retain_backend_result, bool):
        raise TypeError("retain_backend_result must be a boolean.")
    bounded = np.any(np.isfinite(problem.bounds.lower)) or np.any(np.isfinite(problem.bounds.upper))
    if bounded and method.casefold() not in {
        "nelder-mead",
        "powell",
        "l-bfgs-b",
        "tnc",
        "slsqp",
        "trust-constr",
        "cobyla",
        "cobyqa",
    }:
        raise ValueError(f"method {method} does not support bounds.")
    if problem.constraints is not None and method.casefold() not in {
        "slsqp",
        "trust-constr",
        "cobyla",
        "cobyqa",
    }:
        raise ValueError(f"method {method} does not support constraints.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("SciPy local minimization requires one initial point.")
    initial = problem.initial_design[0].copy()
    initial_objective_value = _single_objective(problem, initial)
    derivative_calls = {"gradient": 0, "hessian": 0}

    def derivative(
        callback: Callable[[FloatArray], FloatArray] | None, name: str
    ) -> Callable[[FloatArray], FloatArray] | None:
        """Count actual analytic calls while preserving derivative validation.

        If the analytic callback is absent, return None so the solver can select its derivative
        policy. Otherwise count each actual callback invocation and validate the returned
        derivative. This separates analytic work evidence from solver estimates.
        """
        if callback is None:
            return None

        def evaluate(point: FloatArray) -> FloatArray:
            """Validate one derivative with dimensions fixed by the problem.

            Increment the analytic derivative counter before calling the supplied function. Require
            a
            gradient vector or Hessian matrix with the problem dimension. Matching these shapes
            makes the derivative compatible with SciPy coordinate operations.
            """
            derivative_calls[name] += 1
            values = _real_derivative(callback, point, name=name)
            dimension = problem.bounds.dimension
            expected = (dimension,) if name == "gradient" else (dimension, dimension)
            if values.shape != expected:
                raise ValueError(f"{name} must return shape {expected}.")
            return values

        return evaluate

    history: list[IterationRecord] = []
    iterations = 0

    def callback(intermediate: object, state: object | None = None) -> None:
        """Record the optimizer's current intermediate state.

        If a rich callback state supplies x and fun, use those values. Otherwise evaluate the scalar
        objective at the supplied design. Save a copied point and apply the retained-history limit.
        This records solver progress without sharing design arrays that callers can modify.

        An intermediate iterate is the design currently selected by the solver.
        A rich result object supplies named fields as well as coordinates.

        Parameters
        ----------
        intermediate : object
            Current SciPy iterate, provided either as an array-like design vector
            or as a rich result exposing ``x`` and ``fun``.
        """
        nonlocal iterations
        iterations += 1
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
            IterationRecord(iteration=iterations, point=point.copy(), objective_value=value)
        )
        _limit_history(history, history_limit)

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
        if method.casefold() == "cobyla" and initial_constraints.equality.shape[1]:
            raise ValueError("method COBYLA does not support equality constraints.")
    result = minimize(
        lambda point: _single_objective(problem, point),
        initial,
        method=method,
        bounds=ScipyBounds(problem.bounds.lower, problem.bounds.upper) if bounded else None,
        constraints=scipy_constraints,
        callback=callback,
        options=options,
        jac=derivative(gradient, "gradient"),
        hess=derivative(hessian, "hessian"),
    )
    point = np.asarray(result.x, dtype=np.float64)
    value = float(result.fun)
    status = _scipy_status(method, int(getattr(result, "status", -1)), bool(result.success))
    feasible = bool(problem.bounds.contains(point, tolerance=1e-8)[0]) and (
        problem.constraints is None or bool(problem.constraints.evaluate(point).feasible()[0])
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
        counts=EvaluationCounts(
            gradient=derivative_calls["gradient"]
            if gradient is not None
            else _backend_count(result, "njev"),
            hessian=derivative_calls["hessian"]
            if hessian is not None
            else _backend_count(result, "nhev"),
        ),
        initial_point=initial,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        backend_result=result if retain_backend_result else None,
    )


@account_evaluations
def scipy_differential_evolution(
    problem: OptimizationProblem,
    *,
    seed: int | np.random.Generator | None = None,
    options: dict[str, Any] | None = None,
    history_limit: int | None = None,
    retain_backend_result: bool = True,
) -> OptimizationResult:
    """Run SciPy differential evolution through the common result rules.

    Run serial sample-row callbacks and retain optional generation records.
    Reject parallel or vectorized callback modes before model evaluation because this adapter counts
    rows at the serial interface.

    Serial callbacks run one call at a time.
    Vectorized mode combines evaluations differently, while workers distribute calls across
    processes.
    The counters require the supported row-oriented interface. This function converts problem
    inputs and result fields between SciPy and DesignOpt; it is an adapter.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    seed : int | numpy.random.Generator | None
        Seed or random generator controlling reproducible sampling.
    options : dict[str, Any] | None
        Keyword controls forwarded to
        :func:`scipy.optimize.differential_evolution`; an empty mapping is used
        when omitted. SciPy maxiter limits generations; explicit polish may
        add local evaluations after that budget. This bridge supports serial
        callbacks only: ``vectorized=True`` and ``workers != 1`` reject before
        model evaluation, because the callback inputs and work counts use one sample per row.
    retain_backend_result : bool
        Retain the SciPy OptimizeResult with solver-specific diagnostics.
    history_limit : int | None
        Optional nonnegative cap on retained generation callback records.

    Returns
    -------
    OptimizationResult
        Best population design and objective, translated SciPy termination
        status, evaluation counts, and generation history.
    """

    keyword_options = {} if options is None else dict(options)
    if keyword_options.get("vectorized", False):
        raise ValueError("vectorized=True is not supported by the sample-major SciPy adapter.")
    workers = keyword_options.get("workers", 1)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers != 1:
        raise ValueError("workers must be 1; parallel callback accounting is unsupported.")
    _validate_history_limit(history_limit)
    if not isinstance(retain_backend_result, bool):
        raise TypeError("retain_backend_result must be a boolean.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("SciPy differential evolution requires one initial point.")
    initial = problem.project(problem.initial_design[0])[0]
    initial_objective_value = _single_objective(problem, initial)
    history: list[IterationRecord] = []
    iterations = 0

    def callback(xk: FloatArray, convergence: float = 0.0) -> bool:
        """Record the optimizer's current intermediate state.

        Evaluate the scalar objective at the reported best design, then save a copied point and
        apply the retained-history limit. Return False so this callback does not request solver
        termination. The generation count continues independently of the retained record limit.

        Parameters
        ----------
        xk : FloatArray
            Best design under SciPy's legacy callback calling interface, supported by
            the minimum SciPy version.
        convergence : float
            SciPy population convergence measure; the adapter does not stop from it.

        Returns
        -------
        bool
            Always ``False`` so SciPy continues the differential-evolution run.
        """
        nonlocal iterations
        iterations += 1
        point = np.asarray(xk, dtype=np.float64)
        value = _single_objective(problem, point)
        history.append(
            IterationRecord(iteration=iterations, point=point.copy(), objective_value=value)
        )
        _limit_history(history, history_limit)
        return False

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
    integrality = np.zeros(problem.bounds.dimension, dtype=bool)
    integrality[problem.integer_variables] = True
    result = scipy_de(
        lambda point: _single_objective(problem, point),
        list(zip(problem.bounds.lower, problem.bounds.upper, strict=True)),
        x0=initial,
        seed=seed,
        callback=callback,
        constraints=scipy_constraints,
        integrality=integrality,
        **keyword_options,
    )
    point = np.asarray(result.x, dtype=np.float64)
    feasible = problem.constraints is None or bool(
        problem.constraints.evaluate(point).feasible()[0]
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
        counts=EvaluationCounts(
            gradient=_backend_count(result, "njev"), hessian=_backend_count(result, "nhev")
        ),
        initial_point=initial,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        backend_result=result if retain_backend_result else None,
    )


def _real_derivative(
    callback: Callable[[FloatArray], FloatArray], point: FloatArray, *, name: str
) -> FloatArray:
    """Validate an analytic derivative before a solver can cast its raw output.

    Reject complex, nonnumeric, and NaN or infinite derivative outputs before the solver
    implementation converts them.
    Early validation prevents a solver cast from discarding invalid imaginary components.
    Converting raw values to the required numeric type is coercion; validation must precede it.
    """
    values = _as_real_array(callback(point), name=name)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values


def _backend_count(result: object, name: str) -> int | None:
    """Keep solver-reported derivative work distinct from unavailable evidence.

    Return an available solver derivative count as an integer, or None when it is unavailable.
    An unavailable count must not be reported as zero work.
    """
    value = getattr(result, name, None)
    return None if value is None else int(value)


def _single_objective(problem: OptimizationProblem, point: FloatArray) -> float:
    """Return the sole scalar objective value and reject vector objectives.

    Evaluate one design through the objective callback and require one finite objective value.
    This adapter represents scalar optimization and cannot minimize a vector objective directly.
    """
    value = _as_real_array(
        problem.objective(_as_real_array(point, name="point").reshape(1, -1)), name="objective"
    )
    if value.size != 1:
        raise ValueError("SciPy adapters require a scalar objective.")
    if not np.all(np.isfinite(value)):
        raise ValueError("objective must return a finite scalar.")
    return float(value.reshape(-1)[0])


def _scipy_status(method: str, code: int, success: bool) -> OptimizationStatus:
    """Translate solver numeric termination codes without matching message prose.

    If SciPy reports success, return CONVERGED. Otherwise map known method-specific numeric codes to
    project statuses. Unknown codes return STOPPED. Numeric codes preserve termination meaning
    without depending on solver message wording.
    """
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


def _validate_history_limit(limit: int | None) -> None:
    """Validate an optional retained-iteration cap independently of work budgets.

    Accept a nonnegative integer cap or None and reject boolean caps.
    Retention controls record storage rather than completed solver work.
    """
    from designopt.point.options import _validate_integer

    if limit is not None:
        _validate_integer(limit, "history_limit", 0)


def _limit_history(history: list[IterationRecord], limit: int | None) -> None:
    """Retain the latest capped iterations without resetting their actual IDs.

    Discard the oldest records when history exceeds its cap.
    Keep iteration identifiers unchanged so sparse history still refers to actual work.
    """
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]
