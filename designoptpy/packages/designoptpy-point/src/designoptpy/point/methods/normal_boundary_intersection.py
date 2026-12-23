# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find a boundary point along a line in objective space.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Normal boundary intersection (NBI) starts with one design for each individual
objective minimum. Their objective vectors span the convex hull of individual
minima (CHIM). The column minima of the payoff table estimate the ideal point
F*. Each column of Phi holds one objective vector shifted by F*.

Simplex weights beta select a point Phi @ beta on the shifted hull. The
quasi-normal direction n is the negative sum of the columns of Phi. Rescaling
an objective by a positive factor scales its entire equation by that factor.
This keeps the same intersections in exact arithmetic.

NBI maximizes t subject to F(x) - F* = Phi @ beta + t * n and the original
bounds and constraints. A negative t allows intersections beyond the hull,
away from the ideal point. Some lines miss the feasible region. Even the
furthest feasible point along a line can be dominated by a point off the line.
The scalarized Pareto front driver checks dominance only within its archive.

References
----------
Das and Dennis (1998), Normal-Boundary Intersection, sections 4.3 and 8.
https://doi.org/10.1137/S1052623496307510

Examples
--------
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x[:, 0]**2, (1 - x[:, 0])**2)), [0.5], [0], [1])
>>> scalar = normal_boundary_intersection_problem(problem, [[0, 1], [1, 0]], [0.5, 0.5])
>>> scalar.evaluate_constraints([0.5, 0.25]).equality.tolist()
[[0.0, 0.0]]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.point.problem import OptimizationProblem


class _DegeneratePayoffError(ValueError):
    """The payoff rows do not define a finite line with a nonzero direction."""


@dataclass(frozen=True, slots=True, eq=False)
class _IntersectionResiduals(ImmutableArrayRecord):
    """Measure deviations from the selected line, one row per design."""

    ideal: FloatArray
    origin: FloatArray
    direction: FloatArray

    def __call__(self, values: FloatArray, t: FloatArray) -> FloatArray:
        return (values - self.ideal) - (self.origin + t * self.direction)


def normal_boundary_intersection_problem(
    problem: OptimizationProblem,
    payoff_table: ArrayLike,
    beta: ArrayLike,
) -> OptimizationProblem:
    """Build one normal boundary intersection problem for a vector minimization.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Even an exact solution can be dominated. The driver ``scalarized_pareto_front``
    excludes dominated solutions from its archive. It retains each run and flags
    these solutions with ``dominated_by_archive``.

    Parameters
    ----------
    problem : OptimizationProblem
        Original problem with m finite objective columns, m at least two.
    payoff_table : array_like of shape (m, m)
        Row i holds all objective values from minimizing objective i.
        The rows must be finite and at least two must differ.
    beta : array_like of shape (m,)
        Weights in [0, 1] on the rows. Their sum must be within
        1e-12 of one. The weights are normalized to sum to one.

    Returns
    -------
    OptimizationProblem
        Minimize ``-t`` with a free last coordinate t, initially zero.
        Each objective adds a nonlinear equality to the original constraints.

    Raises
    ------
    ValueError
        The table or weights violate their domains, or the line exceeds float64
        range. Constraint evaluation checks the number of objectives.
    """
    from designoptpy.point.methods.scalarized_pareto_front import _epigraph_problem

    table = as_float_array(payoff_table, name="payoff_table", ndim=2)
    m = len(table)
    if m < 2 or table.shape[1] != m or not np.all(np.isfinite(table)):
        raise ValueError("payoff_table must be a finite square matrix with at least two rows.")
    weights = as_float_array(beta, name="beta", ndim=1)
    if weights.size != m or not np.all((weights >= 0) & (weights <= 1)):
        raise ValueError("beta must hold one finite weight in [0, 1] per payoff row.")
    total = np.sum(weights)
    if abs(total - 1) > 1e-12:
        raise ValueError("beta must sum to one.")

    ideal = np.min(table, axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        phi = (table - ideal).T
        origin = phi @ (weights / total)
        direction = -np.sum(phi, axis=1)
    if not np.all(np.isfinite(origin) & np.isfinite(direction)):
        raise _DegeneratePayoffError("The line from payoff_table exceeds float64 range.")
    if not np.any(direction):
        raise _DegeneratePayoffError("Identical payoff_table rows give a zero direction.")
    return _epigraph_problem(
        problem,
        residuals=_IntersectionResiduals(ideal, origin, direction),
        equality=True,
        maximize=True,
        n_objectives=m,
    )
