# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve coefficient-based linear programs with the SciPy HiGHS solver.

The adapter minimizes c.T*x + constant subject to A*x <= b, E*x = d, and variable bounds. It
passes validated coefficients, method selection, and solver options to HiGHS, a linear
programming engine. It returns LinearProgrammingResult with the candidate, objective, normalized
status, and slack values. The slack values concatenate inequality, lower-bound, and upper-bound
slack in that order. The Python simplex returns the same slack layout. HiGHS reports one status
for the whole solve, so both phase statuses are None (unavailable). If the solver returns no
design, the adapter uses a clipped zero design as a fallback candidate. The failure status
remains available and prevents a successful result. HiGHS satisfies variable bounds only within
its primal feasibility tolerance. The adapter snaps a returned coordinate onto its bound when
the violation is this roundoff.

Limit: HiGHS uses absolute tolerances. At a small objective scale it can report a suboptimal
vertex as optimal: for ``min -1e-8 * x`` on [0, 1] it returns x = 0. The Python ``simplex``
certifies its status with relative checks, at the cost of dense tableaus. Use it for small or
badly scaled programs, and this adapter for large ones.

The constant shifts the reported objective without changing the minimizing design. The adapter
returns an empty pivot history because HiGHS does not expose its internal pivots here. To
inspect Python dense tableau pivots, use methods/simplex.py.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, LinearProgram, solve_linear_program
>>> program = LinearProgram(linear=np.array([-1.0]), constant=0.0, bounds=Bounds([0.0], [2.0]))
>>> result = solve_linear_program(program)
>>> np.allclose(result.point, [2.0], atol=1e-10)
True

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, SupportsFloat, cast

import numpy as np
from scipy.optimize import linprog

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.program_models import LinearProgram, _constraints, typed_program_to_problem
from designoptpy.point.results import (
    EvaluationCounts,
    LinearProgrammingResult,
    OptimizationStatus,
)

_HIGHS_PRIMAL_FEASIBILITY_TOLERANCE = 1e-7


def _snap_bound_roundoff(
    point: np.ndarray, lower: np.ndarray, upper: np.ndarray, tolerance: float
) -> np.ndarray:
    """Move coordinates that violate a bound by solver roundoff onto that bound.

    HiGHS satisfies variable bounds only within its primal feasibility tolerance.
    A returned coordinate can therefore lie slightly outside its bound.
    The function snaps each coordinate whose violation is at most
    ``tolerance * (1 + |bound|)``. It leaves a larger violation unchanged, so the caller's bound
    check still rejects it.

    The relative term keeps the allowance meaningful for bounds far from zero.
    Feasibility tolerance is the largest constraint violation that a solver accepts as satisfied.

    Parameters
    ----------
    point : ndarray
        Design returned by the solver, shape (n_variables,).
    lower, upper : ndarray
        Variable bounds, shape (n_variables,); infinite entries are allowed.
    tolerance : float
        Nonnegative primal feasibility tolerance of the solver.

    Returns
    -------
    ndarray
        Design of the same shape. A coordinate within the allowance lies inside its bounds; a
        coordinate with a larger violation is unchanged.
    """
    below = lower - point
    above = point - upper
    roundoff = (below <= tolerance * (1.0 + np.abs(lower))) & (
        above <= tolerance * (1.0 + np.abs(upper))
    )
    return np.where(roundoff, np.clip(point, lower, upper), point)


@dataclass(frozen=True, slots=True, eq=False)
class LPBackendOptions(ImmutableArrayRecord):
    """Configure the SciPy HiGHS linear programming (LP) solver.

    The defaults are method='highs', max_iterations=100, and no additional solver options. Pass
    max_iterations=None to retain the solver's own iteration limit. The method chooses automatic,
    dual-simplex, or interior-point solving. The options validate HiGHS settings here, so
    unsupported options fail before the solve.

    Dual simplex changes a coefficient basis while maintaining dual feasibility.
    Interior-point methods move through the constraint interior.
    Presolve simplifies redundant or fixed parts before numerical optimization.

    Parameters
    ----------
    max_iterations : int | None
        Nonnegative solver iteration limit, default 100. None retains the
        HiGHS iteration limit.
    method : {'highs', 'highs-ds', 'highs-ipm'}
        Automatic HiGHS selection, dual simplex or interior point.
    backend_options : Mapping[str, object]
        Dictionary-like HiGHS setting names and values for
        presolve, display, time limits, feasibility, optimality,
        and simplex dual-edge selection. Set ``maxiter`` through max_iterations.
        Do not also include it in this mapping.
    """

    max_iterations: int | None = 100
    method: Literal["highs", "highs-ds", "highs-ipm"] = "highs"
    backend_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate method, budget, and supported solver settings.

        The method requires a supported HiGHS method and a mapping of recognized HiGHS options.
        It checks boolean flags, positive numerical controls, and accepted edge-weight
        strategies. This validation keeps solver configuration errors separate from optimization
        termination.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LPBackendOptions`.

        Returns
        -------
        None
            The method validates and initializes this LPBackendOptions instance in place. It
            returns no value.
        """
        if self.max_iterations is not None:
            object.__setattr__(
                self,
                "max_iterations",
                validate_integer(self.max_iterations, "max_iterations", minimum=0),
            )
        object.__setattr__(
            self,
            "method",
            parse_choice(self.method, ("highs", "highs-ds", "highs-ipm"), name="method"),
        )
        if not isinstance(self.backend_options, Mapping):
            raise TypeError("backend_options must be a mapping")
        booleans = {"presolve", "disp"}
        positive = {
            "time_limit",
            "dual_feasibility_tolerance",
            "primal_feasibility_tolerance",
            "ipm_optimality_tolerance",
        }
        for name, value in self.backend_options.items():
            if name in booleans:
                if not isinstance(value, bool):
                    raise TypeError(f"{name} must be boolean")
            elif name in positive:
                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"{name} must be finite and positive")
            elif name == "simplex_dual_edge_weight_strategy":
                if value not in {None, "dantzig", "devex", "steepest", "steepest-devex"}:
                    raise ValueError("simplex_dual_edge_weight_strategy is unsupported")
            else:
                raise ValueError(f"unsupported backend_options key {name!r}")
        ImmutableArrayRecord.__post_init__(self)

    def as_scipy_options(self) -> dict[str, object]:
        """Return a new dictionary containing the HiGHS option entries.

        If max_iterations is supplied, the method adds it as maxiter.
        Otherwise, it omits this control so HiGHS uses its own iteration limit.
        The method does not modify the stored option mapping.

        The method has no explicit inputs. It reads ``backend_options`` and ``max_iterations``
        from this LPBackendOptions instance.

        Returns
        -------
        dict[str, object]
            HiGHS settings and the explicit iteration cap when supplied.
        """
        result = dict(self.backend_options)
        if self.max_iterations is not None:
            result["maxiter"] = self.max_iterations
        return result


def solve_linear_program(
    program: LinearProgram, *, options: LPBackendOptions | None = None
) -> LinearProgrammingResult:
    """Solve a coefficient-based linear program (LP) and return explicit termination evidence.

    The function solves inequalities, equalities, and variable bounds with the selected SciPy
    HiGHS solver. It adds the objective constant after solving and computes slack in caller
    coordinates. If no design is returned, it exposes a clipped zero candidate with the failure
    status. It snaps a returned coordinate that violates its bound by solver roundoff onto that
    bound. The objective and slack are then calculated at the snapped candidate. An optimal
    solver status controls success; a fallback candidate alone cannot establish feasibility or
    optimality.

    The adapter converts the coefficient model into SciPy inputs and its output into common result
    fields. Slack measures the remaining allowance in an inequality or variable bound.

    Parameters
    ----------
    program : LinearProgram
        Validated coefficient-form objective, affine (linear terms plus a constant) constraints, and
        bounds.
    options : LPBackendOptions | None
        Scoped solver selection, iteration budget and HiGHS options.

    Returns
    -------
    LinearProgrammingResult
        Returned design, objective, status, and empty pivot history. ``slack_values`` holds
        ``b - A @ x`` for each inequality row, then ``x - lower`` and ``upper - x`` for each
        variable. ``phase_one_status`` and ``phase_two_status`` are None, because HiGHS does
        not report separate phase results. To retain Python pivot records, use simplex.
    """

    options = LPBackendOptions() if options is None else options
    if not isinstance(options, LPBackendOptions):
        raise TypeError("options must be LPBackendOptions")
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    bounds = list(zip(program.bounds.lower, program.bounds.upper, strict=True))
    scipy_result = linprog(
        program.linear,
        A_ub=inequality_matrix if inequality_matrix.size else None,
        b_ub=inequality_rhs if inequality_rhs.size else None,
        A_eq=equality_matrix if equality_matrix.size else None,
        b_eq=equality_rhs if equality_rhs.size else None,
        bounds=bounds,
        method=options.method,
        options=options.as_scipy_options(),
    )
    status_map = {
        0: OptimizationStatus.OPTIMAL,
        1: OptimizationStatus.MAX_ITERATIONS,
        2: OptimizationStatus.INFEASIBLE,
        3: OptimizationStatus.UNBOUNDED,
        4: OptimizationStatus.NUMERICAL_ERROR,
    }
    status = status_map.get(int(scipy_result.status), OptimizationStatus.NUMERICAL_ERROR)
    if scipy_result.x is not None:
        # LPBackendOptions has already validated this value as finite and positive.
        tolerance = float(
            cast(
                SupportsFloat,
                options.backend_options.get(
                    "primal_feasibility_tolerance", _HIGHS_PRIMAL_FEASIBILITY_TOLERANCE
                ),
            )
        )
        candidate = _snap_bound_roundoff(
            np.asarray(scipy_result.x, dtype=np.float64),
            program.bounds.lower,
            program.bounds.upper,
            tolerance,
        )
    else:
        candidate = np.clip(
            np.zeros(program.bounds.dimension), program.bounds.lower, program.bounds.upper
        )
    objective = float(program.linear @ candidate + program.constant)
    inequality_slack = (
        inequality_rhs - inequality_matrix @ candidate
        if inequality_matrix.size
        else np.empty(0, dtype=np.float64)
    )
    lower_slack = candidate - program.bounds.lower
    upper_slack = program.bounds.upper - candidate
    slack = np.concatenate((inequality_slack, lower_slack, upper_slack))
    problem = typed_program_to_problem(program, name="linear_program", initial_design=candidate)
    return LinearProgrammingResult(
        problem=problem,
        point=candidate,
        objective_value=objective,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=str(scipy_result.message),
        n_iterations=int(getattr(scipy_result, "nit", 0)),
        counts=EvaluationCounts(),
        initial_point=candidate.copy(),
        initial_objective_value=objective,
        history=(),
        slack_values=slack,
        # HiGHS reports one status for the whole solve, not one per simplex phase.
        # None states that phase evidence is unavailable instead of inventing it.
        phase_one_status=None,
        phase_two_status=None,
    )
