# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Convert goal attainment and minimax into scalar constrained problems.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Goal attainment minimizes gamma subject to ``f_i(x) - g_i <= w_i * gamma``.
For positive weights, the smallest feasible gamma at x is the largest
scaled deviation ``(f_i(x) - g_i) / w_i``. A negative gamma then means
every goal is strictly met if the inequalities hold exactly. A solver's
feasibility tolerance can mask a small violation.

A zero weight makes the goal a hard upper limit. A negative weight gives
an upper bound on gamma, so a negative gamma can allow a missed goal.
Without a positive weight, any feasible problem is unbounded below.

Minimax uses zero goals and unit weights. The added variable t bounds
each objective from above. This formulation is called an epigraph.
:func:`~designoptpy.point.scalarize_worst_case` takes the maximum directly,
which can introduce a kink when objectives tie. Both transformations
preserve smoothness when the objectives and original constraints are smooth.
They retain the original bounds and constraints. The constrained solver
supplies the convergence evidence. A local solution gives no global guarantee.

References
----------
Gembicki (1974), goal attainment. Charalambous and Conn (1978), minimax.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import sequential_quadratic_programming
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])), [0.2], [0], [1])
>>> goals = goal_attainment_problem(problem, [0.75, 0.75], [1, 1])
>>> result = sequential_quadratic_programming(goals)
>>> np.allclose(result.point, [0.5, -0.25], atol=1e-6)
True
>>> goal_outcomes(result)
(True, True)
>>> worst = sequential_quadratic_programming(minimax_problem(problem))
>>> np.allclose(worst.point, [0.5, 0.5], atol=1e-6)
True
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.point.methods.scalarized_pareto_front import (
    _epigraph_problem,
    _ExtraConstraints,
    _values,
)
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import OptimizationResult


@dataclass(frozen=True, slots=True, eq=False)
class _GoalResiduals(ImmutableArrayRecord):
    """Keep the original inequality direction for every sign of the weight."""

    goals: FloatArray
    weights: FloatArray

    def __call__(self, values: FloatArray, gamma: FloatArray) -> FloatArray:
        return values - self.goals - gamma * self.weights


def goal_attainment_problem(
    problem: OptimizationProblem, goals: ArrayLike, weights: ArrayLike
) -> OptimizationProblem:
    """Minimize a common relaxation of the objective goals.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Minimization problem with at least two finite objective columns.
    goals : array_like
        Finite vector of upper targets, one per objective.
    weights : array_like
        Finite vector of relaxation rates, one per goal. Zero fixes a limit.
        A negative rate tightens the limit as gamma increases.

    Returns
    -------
    OptimizationProblem
        The last coordinate gamma is free and starts at zero. The last inequality
        columns hold ``F(x) - goals - gamma * weights``. They use the nonlinear
        tolerance of the original problem or its default. :func:`goal_outcomes`
        compares each objective with its goal after a solve.

    Raises
    ------
    TypeError, ValueError
        A vector has the wrong length, rank or domain. Constraint evaluation
        checks the objective count and rejects nonfinite values or residuals.
    """
    targets = as_float_array(goals, name="goals", ndim=1)
    if targets.size < 2 or not np.all(np.isfinite(targets)):
        raise ValueError("goals must contain at least two finite values.")
    rates = as_float_array(weights, name="weights", ndim=1)
    if rates.shape != targets.shape or not np.all(np.isfinite(rates)):
        raise ValueError("weights must contain one finite value per goal.")
    return _epigraph_problem(
        problem, residuals=_GoalResiduals(targets, rates), n_objectives=targets.size
    )


def goal_outcomes(result: OptimizationResult) -> tuple[bool | None, ...]:
    """Observe which goals the returned design meets.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    This call evaluates the original vector objective once outside the solver's
    budget and counts. For noisy objectives, this observation can differ from
    the solver's observation. It does not change the solver's evidence.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result for a problem from :func:`goal_attainment_problem`.

    Returns
    -------
    tuple of bool or None
        One entry per goal, True where ``f_i(x) <= g_i`` without tolerance.
        A NaN result objective or an out-of-domain design gives None for each
        goal without a callback.

    Raises
    ------
    ValueError
        The result lacks the goal constraints, or the objective response has
        the wrong shape or contains a nonfinite value.
    """
    source = result.problem.constraints
    combined = None if source is None else source.combined
    if not isinstance(combined, _ExtraConstraints) or not isinstance(
        combined.residuals, _GoalResiduals
    ):
        raise ValueError("result must come from a goal_attainment_problem.")
    targets = combined.residuals.goals
    if np.isnan(result.objective_value) or not result.problem.domain_contains(result.point)[0]:
        return (None,) * len(targets)
    values = _values(combined.problem, result.point[None, :-1], len(targets))
    return tuple(bool(met) for met in values[0] <= targets)


def minimax_problem(problem: OptimizationProblem) -> OptimizationProblem:
    """Minimize an upper bound on all objectives without taking their maximum.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Minimization problem with at least two finite objective columns.

    Returns
    -------
    OptimizationProblem
        The last coordinate t is free and starts at zero. Each objective adds
        one inequality ``f_i(x) - t <= 0`` with the original nonlinear tolerance
        or its default.

    Raises
    ------
    ValueError
        Constraint evaluation finds too few objectives, a response with the
        wrong shape or a nonfinite objective or residual.
    """
    return _epigraph_problem(problem, residuals=np.subtract)
