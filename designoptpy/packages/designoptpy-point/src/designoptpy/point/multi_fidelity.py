# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Multi-fidelity minimization in a finite design box.

The resource sets the effort for each design, such as the number of simulation steps.
The objective at the largest resource defines the target. Cheaper evaluations can
help select designs for further study when they predict the target ranking.
A ranking can reverse as the resource increases. Values at different resources
therefore need separate comparisons.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.multi_fidelity import MultiFidelityProblem
>>> from designoptpy.point.problem import Bounds
>>> problem = MultiFidelityProblem(
...     lambda x, resource: (x[:, 0] - 1 / resource)**2,
...     Bounds([0.], [1.]), min_resource=1, max_resource=4,
... )
>>> designs = np.array([[0.25], [1.]])
>>> problem.objective(designs, problem.min_resource)
array([0.5625, 0.    ])
>>> problem.objective(designs, problem.max_resource)
array([0.    , 0.5625])
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import Bounds, EvaluationBudget, as_points
from designoptpy.point.results import EvaluationBudgetExceededError, EvaluationCounts


def _resource_amount(value: float, name: str) -> float:
    """Check the resource type before conversion can turn a boolean into a unit of work."""
    # NumPy assigns object dtype to Python integers above the uint64 range.
    if not isinstance(value, int) or isinstance(value, bool):
        scalar = np.asarray(value)
        if scalar.ndim != 0 or scalar.dtype.kind not in "iuf":
            raise TypeError(f"{name} must be a real scalar.")
    try:
        amount = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite.") from error
    if not math.isfinite(amount):
        raise ValueError(f"{name} must be finite.")
    return amount


@dataclass(frozen=True, slots=True, eq=False)
class MultiFidelityProblem(ImmutableArrayRecord):
    """A scalar objective with a range of evaluation costs per design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    objective : callable
        Receives design rows of shape (n, d) and one float resource for all n rows.
        Returns finite real values of shape (n,) or (n, 1) in input order.
    bounds : Bounds
        One closed finite interval per variable. Equal endpoints fix a variable.
    min_resource : float
        Smallest resource per design. Positive and finite.
    max_resource : float
        Largest resource per design. Finite and at least ``min_resource``.
    evaluation_budget : EvaluationBudget | None, default=None
        Optional cap on objective rows per solver call, including repeated designs.
    resource_budget : float | None, default=None
        Optional finite nonnegative cap on total resource per solver call.
        Each row costs the full requested amount, including each promotion to a higher
        resource. The cap applies to the exact sum of the supplied floating-point costs.
        For example, three designs at resource 2 and one promotion to resource 4
        use four rows and ``3 * 2 + 4 = 10`` resource units.

    Raises
    ------
    TypeError
        The objective is not callable, or the bounds, resource or budget has the wrong type.
    ValueError
        A bound is infinite, or a resource amount lies outside its domain.
    """

    objective: Callable[[FloatArray, float], FloatArray]
    bounds: Bounds
    min_resource: float
    max_resource: float
    evaluation_budget: EvaluationBudget | None = None
    resource_budget: float | None = None

    def __post_init__(self) -> None:
        """Validate the design and resource domains before sampling."""
        if not callable(self.objective):
            raise TypeError("objective must be callable.")
        if not isinstance(self.bounds, Bounds):
            raise TypeError("bounds must be Bounds.")
        if not (np.all(np.isfinite(self.bounds.lower)) and np.all(np.isfinite(self.bounds.upper))):
            raise ValueError("bounds must be finite.")
        minimum = _resource_amount(self.min_resource, "min_resource")
        maximum = _resource_amount(self.max_resource, "max_resource")
        if minimum <= 0:
            raise ValueError("min_resource must be positive.")
        if maximum < minimum:
            raise ValueError("max_resource must be at least min_resource.")
        object.__setattr__(self, "min_resource", minimum)
        object.__setattr__(self, "max_resource", maximum)
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        if self.resource_budget is not None:
            budget = _resource_amount(self.resource_budget, "resource_budget")
            if budget < 0:
                raise ValueError("resource_budget must be nonnegative.")
            object.__setattr__(self, "resource_budget", budget)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class MultiFidelityCounts(EvaluationCounts):
    """Objective rows, callback batches and resource spent in one solver call.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    resource : float, default=0.0
        Sum of the resource charges in :class:`MultiFidelityProblem`, rounded to a float.
        Positive infinity means the total overflowed.
    """

    resource: float = 0.0


class _MultiFidelityEvaluator:
    """Reserve batches against both the row and resource limits."""

    def __init__(self, problem: MultiFidelityProblem, max_evaluations: int | None = None) -> None:
        self.problem = problem
        budget = problem.evaluation_budget
        self.limit = None if budget is None else budget.total
        if max_evaluations is not None:
            cap = validate_integer(max_evaluations, "max_evaluations", minimum=0)
            self.limit = cap if self.limit is None else min(cap, self.limit)
        self.rows = 0
        self.batches = 0
        # A rounded running total can lose small charges next to a large one.
        self.spent = Fraction()

    def counts(self) -> MultiFidelityCounts:
        """Return a snapshot of the work that reached the objective."""
        try:
            resource = float(self.spent)
        except OverflowError:
            resource = math.inf
        return MultiFidelityCounts(
            objective=self.rows,
            objective_batches=self.batches,
            constraint_batches=0,
            resource=resource,
        )

    def affordable_rows(self, requested: int, resource: float) -> int:
        """Return how many requested rows fit at this resource before sampling a rung."""
        size = validate_integer(requested, "requested", minimum=0)
        resource = _resource_amount(resource, "resource")
        if not self.problem.min_resource <= resource <= self.problem.max_resource:
            raise ValueError("resource must lie between min_resource and max_resource.")
        if self.limit is not None:
            size = min(size, self.limit - self.rows)
        if self.problem.resource_budget is not None:
            remaining = Fraction(self.problem.resource_budget) - self.spent
            size = min(size, remaining // Fraction(resource))
        return size

    def objective(self, points: FloatArray, resource: float) -> FloatArray:
        """Evaluate the entire batch or deny it without spending any rows or resource."""
        bounds = self.problem.bounds
        designs = as_points(points, dimension=bounds.dimension)
        if not np.all(bounds.contains(designs)):
            raise ValueError("points must lie inside bounds.")
        size = designs.shape[0]
        if self.affordable_rows(size, resource) < size:
            raise EvaluationBudgetExceededError(
                "objective", size, {"objective": self.rows}, {"objective": self.batches}
            )
        if size == 0:
            return np.empty(0)
        amount = float(resource)
        inputs = designs.copy()
        self.rows += size
        self.batches += 1
        self.spent += size * Fraction(amount)
        values = as_float_array(self.problem.objective(inputs, amount), name="objective")
        if values.shape not in ((size,), (size, 1)):
            raise ValueError("objective must return shape (batch_size,) or (batch_size, 1).")
        if not np.all(np.isfinite(values)):
            raise ValueError("objective must return only finite values.")
        return values.reshape(-1).copy()
