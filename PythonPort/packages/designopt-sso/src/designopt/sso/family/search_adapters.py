"""Connect continuous solvers to product-family searches and qualify their proposals.

Family constraints are residual vectors that are feasible at or below zero. A constraint function
returns either an inequality array or an ``(inequality, equality)`` tuple; an equality is feasible
when its absolute residual is at most ``1e-8``. Negative infinity marks an inactive residual and
positive infinity rejects a design. NaN is an error.

A numerical solver needs finite values. At the solver boundary, explicit infinite signals become
finite placeholders: they guide the solver but prove nothing. Every proposal is then qualified
against the raw objective and constraints, so a solver result is a proposal, never evidence by
itself. The qualification keeps a feasible start design when the proposal is invalid or worse.
The best verified design kept so far is called the incumbent.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, cast

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray, as_float_array, as_vector
from designopt.core.evaluation import finite_solver_residuals
from designopt.sso.family.search_state import SubproblemResult

type ScalarObjective = Callable[[FloatArray], float]
type InequalityConstraint = Callable[[FloatArray], FloatArray]


class BoundedOptimizer(Protocol):
    """Caller-supplied continuous optimizer used by exhaustive and nested family searches.

    The optimizer receives a scalar objective, a start vector, coordinate bounds, and an optional
    constraint that is feasible at or below zero. It returns a proposed design, its cost, and solver
    output. Objects qualify by supplying this call signature (structural typing).
    """

    def __call__(
        self,
        objective: ScalarObjective,
        initial_design: FloatArray,
        lower_bounds: FloatArray,
        upper_bounds: FloatArray,
        constraint: InequalityConstraint | None,
        **options: object,
    ) -> SubproblemResult:
        """Minimize ``objective`` subject to the bounds and ``constraint(x) <= 0``.

        Parameters
        ----------
        objective : callable
            Scalar objective for one design vector.
        initial_design : FloatArray
            Start vector in bound order.
        lower_bounds, upper_bounds : FloatArray
            Bound vectors with the start vector's width.
        constraint : callable or None
            Residual vector that is feasible at or below zero, or ``None``.
        **options : object
            Settings accepted by the chosen optimizer.

        Returns
        -------
        SubproblemResult
            Proposed design, cost, and solver output. The family workflow qualifies it.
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
) -> SubproblemResult:
    """Minimize a bounded continuous design with SciPy Sequential Least Squares Programming (SLSQP).

    Run the bounded solver and reevaluate the objective at its proposed design. Inequality residuals
    are negated for SciPy's nonnegative-feasible inequality convention. The result is a proposal:
    it can violate constraints even when its cost is finite, and a failed solve keeps its design.
    Family workflows qualify it; direct callers must check bounds, constraints, and
    ``result.output.success``.

    SLSQP solves a sequence of local quadratic approximations with linearized constraints.
    It finds a local minimum, not a certified global minimum. Finite differences estimate
    derivatives from nearby values; complex-step mode uses a small imaginary perturbation.

    Parameters
    ----------
    objective : ScalarObjective
        Scalar objective for one design vector.
    initial_design : FloatArray
        Start vector in bound order.
    lower_bounds, upper_bounds : FloatArray
        Equal-length bound vectors.
    constraint : InequalityConstraint | None
        Residual vector that is feasible at or below zero, or ``None``.
    options : mapping or None
        SLSQP controls: ``maxiter`` (positive integer), ``ftol``, ``eps``, ``finite_diff_rel_step``
        (positive finite values), and ``disp`` (Boolean). Unknown settings raise.
    tolerance : float or None
        Positive finite SciPy stopping tolerance; ``None`` keeps the solver default.
    jacobian : callable, {"2-point", "3-point", "cs"}, or None
        Objective derivative function or finite-difference mode; ``None`` keeps the SLSQP default.
        Complex-step mode requires a complex-compatible objective.

    Returns
    -------
    SubproblemResult
        Proposed design, reevaluated objective, and the SciPy result as output.

    Raises
    ------
    ValueError
        Bounds, start design, or solver controls violate their input rules.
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
            """Return negated residuals, which SciPy treats as feasible at or above zero.

            Parameters
            ----------
            design : FloatArray
                Candidate design supplied by SciPy.

            Returns
            -------
            FloatArray
                ``-constraint(design)``; each entry is nonnegative when its residual is
                satisfied.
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
    return SubproblemResult(design, cost, result)


def _constraint_values(value: object, *, inequality_tolerance: float = 0.0) -> FloatArray:
    """Return family constraint residuals that are feasible at or below zero.

    Flatten an inequality array, or an ``(inequality, equality)`` tuple into the inequality
    residuals followed by ``abs(equality) - 1e-8``. Subtract ``inequality_tolerance`` from the
    inequality residuals. Final family qualification uses ``1e-8``; common-design searches keep the
    strict default. Compare the returned residuals with zero and add no further tolerance, so each
    allowance applies once.

    Parameters
    ----------
    value : object
        Inequality residuals, or a tuple ``(inequality, equality)`` of residual arrays.
    inequality_tolerance : float, default=0.0
        Finite nonnegative allowance subtracted from each inequality residual.

    Returns
    -------
    FloatArray
        Flat residual vector without NaN: inequalities first, then equalities. A residual at
        or below zero is satisfied; infinite residuals are kept.

    Raises
    ------
    ValueError
        If the tolerance is negative or not finite, a tuple has a length other than two, or a
        residual is NaN.
    """
    if not np.isfinite(inequality_tolerance) or inequality_tolerance < 0.0:
        raise ValueError("inequality_tolerance must be finite and nonnegative")
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("constraint tuple must contain inequality and equality values")
        inequality = as_float_array(value[0], name="constraint inequality").reshape(-1)
        equality = as_float_array(value[1], name="constraint equality").reshape(-1)
        result = np.concatenate((inequality - inequality_tolerance, np.abs(equality) - 1e-8))
    else:
        result = (
            as_float_array(value, name="constraint_function").reshape(-1) - inequality_tolerance
        )
    if np.any(np.isnan(result)):
        raise ValueError("constraint_function must not contain NaN")
    return result


def _finite_solver_objective(
    objective: ScalarObjective,
    *,
    allow_inactive_score: bool = False,
) -> ScalarObjective:
    """Return the objective with finite placeholders for explicit infinite signals.

    Positive infinity becomes one. With ``allow_inactive_score``, negative infinity (an inactive
    common-design score) becomes minus one; otherwise it raises. NaN and nonscalar values raise.
    The placeholders guide numerical work only; callers qualify the raw values afterward.

    Parameters
    ----------
    objective : ScalarObjective
        Raw objective that returns one real value per design.
    allow_inactive_score : bool, default=False
        If True, map negative infinity to minus one instead of raising.

    Returns
    -------
    ScalarObjective
        Wrapped objective that returns a finite float.
    """

    def evaluate(design: FloatArray) -> float:
        """Return a finite solver value while keeping malformed results diagnostic.

        Parameters
        ----------
        design : FloatArray, shape (n_variables,)
            Design proposed by the solver.

        Returns
        -------
        float
            The raw value when it is finite; ``1.0`` for ``+inf``; ``-1.0`` for ``-inf`` when
            ``allow_inactive_score`` is True.

        Raises
        ------
        ValueError
            If the raw value is not a scalar, is NaN, or is ``-inf`` while
            ``allow_inactive_score`` is False.
        """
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
    """Return finite residual placeholders plus one rejection channel, or ``None``.

    :func:`designopt.core.evaluation.finite_solver_residuals` replaces infinite residuals. The
    appended final channel is ``+1`` when any raw residual is positive infinity and ``-1``
    otherwise, so explicit rejection stays visible independently of other residual magnitudes.

    Parameters
    ----------
    constraint : InequalityConstraint | None
        Raw residual function, feasible at or below zero, or ``None``.

    Returns
    -------
    InequalityConstraint | None
        Wrapped function that returns ``n_residuals + 1`` finite values, or ``None`` without a
        constraint.
    """
    if constraint is None:
        return None

    def evaluate(design: FloatArray) -> FloatArray:
        """Keep raw positive infinity rejected while presenting finite solver residuals.

        Parameters
        ----------
        design : FloatArray, shape (n_variables,)
            Design proposed by the solver.

        Returns
        -------
        FloatArray, shape (n_residuals + 1,)
            Raw residuals with ``-inf`` replaced by ``-1`` and ``+inf`` by ``+1``, then one
            rejection channel: ``+1`` when any raw residual is ``+inf``, else ``-1``. A value
            at or below zero is satisfied.

        Raises
        ------
        ValueError
            If a raw residual is NaN.
        """
        raw = as_float_array(constraint(design), name="optimizer constraint").reshape(-1)
        finite = finite_solver_residuals(raw[None, :])[0]
        return np.append(finite, 1.0 if np.any(np.isposinf(raw)) else -1.0)

    return evaluate


def _solve_bounded_subproblem(
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult],
    optimizer_options: Mapping[str, object] | None,
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
) -> SubproblemResult:
    """Solve one bounded family subproblem and return only a qualified design.

    Steps:

    1. Call the optimizer with finite solver placeholders and the expanded option mapping.
    2. Accept the proposal only if its width matches, its reported cost and coordinates are finite,
       it lies within the bounds up to ``1e-10``, and its raw residuals are at most zero.
       A rejected proposal becomes an unavailable design with infinite cost.
    3. Recompute the cost of an accepted design with the raw objective. A cost that is not finite
       also makes the design unavailable.
    4. If the start design satisfies the constraints and has a finite, lower raw cost, keep it.

    The solver output is kept in every case for diagnosis. ``constraint`` must already contain
    every tolerance, so this routine compares its residuals with zero.

    Parameters
    ----------
    optimizer : BoundedOptimizer | callable
        Bounded optimizer called as ``optimizer(objective, initial_design, lower_bounds,
        upper_bounds, constraint, **optimizer_options)``.
    optimizer_options : Mapping[str, object] | None
        Keywords passed to ``optimizer``.
    objective : ScalarObjective
        Raw objective. Positive infinity means an unavailable design.
    initial_design : FloatArray, shape (n,)
        Start design inside the bounds.
    lower_bounds, upper_bounds : FloatArray, shape (n,)
        Finite ordered bounds.
    constraint : InequalityConstraint | None
        Raw residual function with every tolerance already applied, or ``None``.

    Returns
    -------
    SubproblemResult
        The qualified design and its finite raw cost, or ``design=None`` and ``cost=inf``
        when neither the proposal nor the start qualifies. ``output`` is the solver output.

    Raises
    ------
    ValueError
        The optimizer proposes a design with the wrong width.
    """
    configurable_optimizer = cast(Callable[..., SubproblemResult], optimizer)
    proposal = configurable_optimizer(
        _finite_solver_objective(objective),
        initial_design,
        lower_bounds,
        upper_bounds,
        _finite_solver_constraint(constraint),
        **dict(optimizer_options or {}),
    )
    result = SubproblemResult(None, np.inf, proposal.output)
    design = proposal.design
    if design is not None:
        if design.size != lower_bounds.size:
            raise ValueError("optimizer design width does not match the subproblem")
        accepted = bool(
            np.isfinite(proposal.cost)
            and np.all(np.isfinite(design))
            and np.all(design >= lower_bounds - 1e-10)
            and np.all(design <= upper_bounds + 1e-10)
            and (constraint is None or np.all(constraint(design) <= 0.0))
        )
        if accepted:
            value = objective(design)
            if np.isfinite(value):
                result = SubproblemResult(design, value, proposal.output)
    if constraint is None or np.all(constraint(initial_design) <= 0):
        initial_cost = objective(initial_design)
        if np.isfinite(initial_cost) and (result.design is None or initial_cost < result.cost):
            result = SubproblemResult(initial_design, initial_cost, proposal.output)
    return result
