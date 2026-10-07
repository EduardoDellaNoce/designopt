"""Adapt continuous optimizers to product-family search input and result rules.

Adapters return a bounded candidate design, its cost, and solver diagnostics.
Candidate validation independently checks finite values, bounds, and constraint feasibility before
accepting the result.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray, as_float_array, as_vector
from designopt.core.evaluation import finite_solver_residuals
from designopt.sso.family.search_state import OptimizationResult

type ScalarObjective = Callable[[FloatArray], float]
type InequalityConstraint = Callable[[FloatArray], FloatArray]


def _finite_solver_objective(
    objective: ScalarObjective,
    *,
    allow_inactive_score: bool = False,
) -> ScalarObjective:
    """Adapt an explicit infinite signal only at the numerical solver boundary.

    Keep finite values unchanged. Positive infinity receives the finite placeholder one.
    Optional negative-infinity scores receive minus one. These placeholders guide numerical
    work; the caller must qualify the raw objective, constraints, and membership afterward.
    They are not engineering measurements or feasibility evidence.

    Parameters
    ----------
    objective : callable
        Raw scalar objective or common-design score.
    allow_inactive_score : bool, default=False
        Permit negative infinity as an inactive common-design score. Ordinary costs remain finite.

    Returns
    -------
    callable
        Scalar solver objective with finite placeholders for the permitted signals.
    """

    def evaluate(design: FloatArray) -> float:
        """Return a finite solver value while keeping malformed results diagnostic."""
        value = as_float_array(objective(design), name="optimizer objective")
        if value.ndim or np.isnan(value):
            raise ValueError("optimizer objective must be scalar and must not contain NaN")
        if np.isposinf(value):
            return 1.0
        if np.isneginf(value):
            if allow_inactive_score:
                return -1.0
            raise ValueError("ordinary optimizer objective must not be negative infinity")
        return float(value)

    return evaluate


def _finite_solver_constraint(
    constraint: InequalityConstraint | None,
) -> InequalityConstraint | None:
    """Append a rejection inequality to finite solver-only residual placeholders.

    The final extra channel is positive one when any raw residual is positive infinity.
    It is negative one otherwise. This channel keeps explicit rejection independent of
    other residual magnitudes. The raw constraint still decides final qualification.

    Parameters
    ----------
    constraint : callable or None
        Raw nonpositive-feasible residual function. None means no constraint function.

    Returns
    -------
    callable or None
        Finite constraint function with a stable extra rejection channel, or None.
    """
    if constraint is None:
        return None

    def evaluate(design: FloatArray) -> FloatArray:
        """Keep raw positive infinity rejected while presenting finite solver residuals."""
        raw = as_float_array(constraint(design), name="optimizer constraint").reshape(-1)
        finite = finite_solver_residuals(raw[None, :])[0]
        return np.append(finite, 1.0 if np.any(np.isposinf(raw)) else -1.0)

    return evaluate


class BoundedOptimizer(Protocol):
    """Caller-supplied continuous optimizer used by exhaustive and nested searches.

    Accept a scalar objective, initial vector, coordinate bounds, and optional nonpositive-feasible
    constraint. Return a proposed design, cost, and solver output for independent validation by the
    family workflow.

    Objects qualify by supplying the required call method. This is structural typing; Protocol
    declares the optimizer interface.
    """

    def __call__(
        self,
        objective: ScalarObjective,
        initial_design: FloatArray,
        lower_bounds: FloatArray,
        upper_bounds: FloatArray,
        constraint: InequalityConstraint | None,
        **options: object,
    ) -> OptimizationResult:
        """Minimize an objective subject to bounds and ``constraint(x) <= 0``.

        Parameters
        ----------
        objective : callable
            Scalar objective for one continuous design vector.
        initial_design : FloatArray
            Initial vector in the same coordinate order as the bounds.
        lower_bounds, upper_bounds : FloatArray
            Ordered bound vectors matching the initial vector's width.
        constraint : callable or None
            Nonpositive-feasible residual vector, or no additional constraints.
        **options : object
            Settings accepted by the chosen optimizer.

        Returns
        -------
        OptimizationResult
            Proposed design, cost, and optimizer-specific diagnostics.
            The family coordinator independently qualifies the raw result.
        """


def scipy_bounded_optimizer(
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
    *,
    options: Mapping[str, object] | None = None,
    tolerance: float | None = None,
    jacobian: Callable[[FloatArray], FloatArray] | str | None = None,
) -> OptimizationResult:
    """Minimize bounded continuous designs with SciPy Sequential Least Squares Programming (SLSQP).

    Run the bounded solver and reevaluate its objective at the proposed design.
    The result is a proposal. It can violate constraints even when its cost is finite.
    Family workflows independently qualify it before accepting or caching it.
    Direct callers must check bounds, constraints, and result.output.success.
    Negate nonpositive toolbox residuals for SciPy's nonnegative inequality convention.
    SLSQP solves local quadratic approximations with linearized constraints. It does not prove a
    global minimum.
    Finite differences estimate derivatives from nearby values. Complex-step mode uses a small
    imaginary perturbation.

    Parameters
    ----------
    objective : ScalarObjective
        Function or object that can be called evaluating the scalar objective or its row-aligned
        values.
    initial_design : FloatArray
        Initial continuous design vector. Its entries correspond to the supplied variable bounds.
    lower_bounds : FloatArray
        One lower limit or an array that broadcasts to the data shape.
    upper_bounds : FloatArray
        One upper limit or an array that broadcasts to the data shape.
    constraint : InequalityConstraint | None
        Function or object that can be called returning residuals that are feasible at or below zero
        for one design.
    options : mapping or None
        SLSQP controls: maxiter (positive integer), ftol, eps, finite_diff_rel_step
        (positive finite values) and disp (Boolean). Unknown settings raise.
    tolerance : float or None
        Positive finite SciPy stopping tolerance; None retains solver defaults.
    jacobian : callable, {"2-point", "3-point", "cs"}, or None
        Objective derivative function or object that can be called or finite-difference mode. None
        retains
        SLSQP defaults; complex-step requires a complex-compatible objective.

    Returns
    -------
    OptimizationResult
        Proposed design, reevaluated objective, and the SciPy solver trace.
        A failed solve can still return a finite design and cost. The adapter
        does not replace infeasible proposals with an unavailable design.

    Raises
    ------
    ValueError
        Bounds, initial design or solver controls violate their input and result rules.
    """

    lower = as_vector(lower_bounds, name="lower_bounds")
    upper = as_vector(upper_bounds, name="upper_bounds", size=lower.size)
    initial = as_vector(initial_design, name="initial_design", size=lower.size)
    if np.any(lower > upper):
        raise ValueError("lower bounds must not exceed upper bounds")
    if options is not None and not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    settings = dict(options or {})
    supported = {"maxiter", "ftol", "eps", "disp", "finite_diff_rel_step"}
    unknown = set(settings) - supported
    if unknown:
        raise ValueError(f"unsupported SLSQP options: {sorted(unknown)}")
    if "maxiter" in settings and (
        isinstance(settings["maxiter"], bool)
        or not isinstance(settings["maxiter"], (int, np.integer))
        or settings["maxiter"] < 1
    ):
        raise ValueError("maxiter must be a positive integer")
    for name in ("ftol", "eps", "finite_diff_rel_step"):
        if name in settings:
            values = np.asarray(settings[name])
            if (
                values.dtype.kind not in "iuf"
                or not np.all(np.isfinite(values))
                or np.any(values <= 0)
            ):
                raise ValueError(f"{name} must be finite and positive")
    if "disp" in settings and not isinstance(settings["disp"], (bool, np.bool_)):
        raise ValueError("disp must be Boolean")
    if tolerance is not None and (
        isinstance(tolerance, bool) or not np.isfinite(tolerance) or tolerance <= 0
    ):
        raise ValueError("tolerance must be finite and positive or None")
    if (
        jacobian is not None
        and not callable(jacobian)
        and jacobian not in {"2-point", "3-point", "cs"}
    ):
        raise ValueError("jacobian must be a callable or supported differentiation mode")
    scipy_constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:

        def scipy_constraint(design: FloatArray) -> FloatArray:
            """Convert nonpositive toolbox constraints to SciPy's convention.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            FloatArray
                Negated constraint vector for SciPy's nonnegative-feasibility convention.
            """
            return np.asarray(-constraint(design), dtype=np.float64)

        scipy_constraints = ({"type": "ineq", "fun": scipy_constraint},)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=scipy_constraints,
        options=settings,
        tol=tolerance,
        jac=jacobian,
    )
    design = np.asarray(result.x, dtype=np.float64)
    cost = float(objective(design))
    return OptimizationResult(design, cost, result)


def _validate_optimizer_candidate(
    result: OptimizationResult,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    *,
    constraint_tolerance: float = 1e-8,
) -> OptimizationResult:
    """Accept a finite, in-bounds family optimizer candidate satisfying its constraints.

    Require a finite design and cost, matching width, tolerated bounds, and satisfied residuals. An
    invalid proposal becomes an unavailable design with infinite cost while its solver output
    remains available for diagnosis.

    Parameters
    ----------
    result : OptimizationResult
        Solver proposal; an unavailable design is retained unchanged.
    lower_bounds, upper_bounds : FloatArray
        Subproblem bounds. Designs may exceed a bound by at most ``1e-10``.
    constraint : callable or None
        Optional nonpositive residuals.
    constraint_tolerance : float, default=1e-8
        Residual acceptance allowance. Use zero for residuals whose inequality
        and equality tolerances have already been applied.

    Returns
    -------
    OptimizationResult
        The accepted proposal, or an unavailable design with infinite cost and
        the original implementation-specific solver output. Wrong design width raises ValueError.
    """
    if not np.isfinite(constraint_tolerance) or constraint_tolerance < 0.0:
        raise ValueError("constraint_tolerance must be finite and nonnegative")
    if result.design is None:
        return result
    design = result.design
    if design.size != lower_bounds.size:
        raise ValueError("optimizer design width does not match the subproblem")
    feasible = bool(
        np.isfinite(result.cost)
        and np.all(np.isfinite(design))
        and np.all(design >= lower_bounds - 1e-10)
        and np.all(design <= upper_bounds + 1e-10)
        and (constraint is None or np.all(constraint(design) <= constraint_tolerance))
    )
    return result if feasible else OptimizationResult(None, np.inf, result.output)
