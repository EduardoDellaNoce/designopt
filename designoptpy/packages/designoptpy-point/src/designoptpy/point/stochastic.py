# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stochastic optimization of a mean loss over a fixed set of samples.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Each sample defines a differentiable loss. Differentiation commutes with the finite
sum, so averaging sample gradients gives the gradient of the mean loss. A uniformly
drawn subset gives an unbiased estimate at a fixed design. Its gradient can vanish
even when the full gradient is large.

Stationarity uses all samples in index order at the initial and final designs.
The test in :mod:`designoptpy.point.methods` projects the mean gradient onto the
free directions of the box. Projection must follow averaging because sample gradients
that point in opposite directions can cancel. Stationarity alone cannot prove a minimum.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.stochastic import StochasticProblem
>>> targets = np.array([1., 3., 5.])
>>> problem = StochasticProblem(
...     lambda x, i: 0.5 * (x[:, 0] - targets[i]) ** 2,
...     lambda x, i: x - targets[i, None],
...     n_samples=3, initial_design=np.array([1.]),
... )
>>> x = np.repeat(problem.initial_design[None, :], 3, axis=0)
>>> problem.gradient(x[:1], np.array([0]))
array([[0.]])
>>> problem.gradient(x, np.arange(3)).mean(axis=0)
array([-2.])
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_integer_array,
)
from designoptpy.core.validation import validate_integer
from designoptpy.point.methods._gradient import _projected_gradient
from designoptpy.point.problem import Bounds, EvaluationBudget, as_points
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class StochasticProblem(ImmutableArrayRecord):
    """Mean loss and gradient of a finite sample set, with optional design bounds.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Both callbacks receive ``(points, sample_indices)``. Each of the b rows of
    ``points`` repeats one design of d variables. Row j uses sample ``sample_indices[j]``.
    Each callback returns finite real rows in input order. The solver takes the mean
    over rows, including each occurrence of a repeated index.

    Attributes
    ----------
    objective : callable
        Maps arrays of shapes (b, d) and (b,) to sample losses of shape (b,) or (b, 1).
    gradient : callable
        Maps the same inputs to sample gradients of shape (b, d), even for a single row.
    n_samples : int
        Positive sample count that fits a NumPy dimension. Indices run from zero
        through ``n_samples - 1``.
    initial_design : FloatArray
        One nonempty finite design inside the box. A single row becomes a vector.
    bounds : Bounds | None, default=None
        One closed interval per variable. None leaves all variables unbounded.
    evaluation_budget : EvaluationBudget | None, default=None
        Optional cap on the sum of ``counts.objective`` and ``counts.gradient``.
        Each callback costs one row per sample. Each full-gradient check costs
        ``n_samples`` gradient rows. A full objective costs ``n_samples`` additional
        objective rows. A batch that would exceed the cap spends no rows.

    Raises
    ------
    TypeError
        A callback is not callable, or a count, bounds, or budget has the wrong type.
    ValueError
        The sample count is out of range, or the initial design violates its domain.
    """

    objective: Callable[[FloatArray, IntArray], FloatArray]
    gradient: Callable[[FloatArray, IntArray], FloatArray]
    n_samples: int
    initial_design: FloatArray
    bounds: Bounds | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Check the callback and design contracts before a solver spends any rows."""
        if not callable(self.objective):
            raise TypeError("objective must be callable.")
        if not callable(self.gradient):
            raise TypeError("gradient must be callable.")
        count = validate_integer(self.n_samples, "n_samples", minimum=1)
        if count > np.iinfo(np.intp).max:
            raise ValueError("n_samples must fit a NumPy array dimension.")
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        points = as_points(self.initial_design, name="initial_design")
        if points.shape[0] != 1 or points.shape[1] == 0:
            raise ValueError("initial_design must contain exactly one nonempty design.")
        if self.bounds is not None:
            if not isinstance(self.bounds, Bounds):
                raise TypeError("bounds must be Bounds or None.")
            if self.bounds.dimension != points.shape[1]:
                raise ValueError("bounds must have one interval per design variable.")
            if not self.bounds.contains(points)[0]:
                raise ValueError("initial_design must lie inside bounds.")
        object.__setattr__(self, "n_samples", count)
        object.__setattr__(self, "initial_design", points[0])
        ImmutableArrayRecord.__post_init__(self)

    @property
    def design_bounds(self) -> Bounds:
        """Design box, with infinite limits when the caller supplied no bounds."""
        if self.bounds is not None:
            return self.bounds
        dimension = self.initial_design.size
        return Bounds(np.full(dimension, -np.inf), np.full(dimension, np.inf))


def _mean(values: FloatArray) -> float:
    """Keep small terms when sample gradients nearly cancel at a stationary point."""
    try:
        return math.fsum(values) / values.size
    except OverflowError:
        # Exact ratios preserve small terms that scaling large values could erase.
        return float(statistics.mean(values))


class _StochasticEvaluator:
    """Count sample rows under the tighter of the problem and solver limits."""

    def __init__(self, problem: StochasticProblem, max_evaluations: int | None = None) -> None:
        self.problem = problem
        self.bounds = problem.design_bounds
        budget = problem.evaluation_budget
        self.limit = None if budget is None else budget.total
        if max_evaluations is not None:
            cap = validate_integer(max_evaluations, "max_evaluations", minimum=0)
            self.limit = cap if self.limit is None else min(cap, self.limit)
        self.rows = {"objective": 0, "gradient": 0}
        self.batches = {"objective": 0, "gradient": 0}

    def counts(self) -> EvaluationCounts:
        """Return a snapshot of the sample counts and objective calls."""
        return EvaluationCounts(
            objective=self.rows["objective"],
            objective_batches=self.batches["objective"],
            gradient=self.rows["gradient"],
            constraint_batches=0,
        )

    def _evaluate(
        self, kind: Literal["objective", "gradient"], point: FloatArray, indices: IntArray | None
    ) -> FloatArray:
        """Reserve one entire batch, then evaluate the rows on private callback inputs."""
        if point.shape != self.problem.initial_design.shape or not self.bounds.contains(point)[0]:
            raise ValueError("point must be one finite design vector inside bounds.")
        size = self.problem.n_samples
        if indices is not None:
            indices = as_integer_array(
                indices, name="sample_indices", ndim=1, minimum=0, maximum=size - 1
            )
            size = indices.size
            if size == 0:
                raise ValueError("sample_indices must contain at least one index.")
        if self.limit is not None and sum(self.rows.values()) + size > self.limit:
            raise EvaluationBudgetExceededError(kind, size, self.rows, self.batches)

        samples = np.arange(size, dtype=np.int64) if indices is None else indices.copy()
        points = np.repeat(point[None, :], size, axis=0)
        callback = self.problem.objective if kind == "objective" else self.problem.gradient
        self.rows[kind] += size
        self.batches[kind] += 1
        values = as_float_array(callback(points, samples), name=kind)
        if kind == "objective":
            if values.shape not in ((size,), (size, 1)):
                raise ValueError("objective must return shape (batch_size,) or (batch_size, 1).")
        elif values.shape != (size, point.size):
            raise ValueError("gradient must return shape (batch_size, n_variables).")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{kind} must return only finite values.")
        return values

    def objective(self, point: FloatArray, sample_indices: IntArray | None = None) -> float:
        """Return the mean loss on this batch, or on all samples when indices are absent."""
        return _mean(self._evaluate("objective", point, sample_indices).reshape(-1))

    def gradient(self, point: FloatArray, sample_indices: IntArray | None = None) -> FloatArray:
        """Return the mean gradient on this batch, or on all samples when indices are absent."""
        rows = self._evaluate("gradient", point, sample_indices)
        return np.array([_mean(column) for column in rows.T], dtype=np.float64)

    def initial_stationarity_scale(self) -> float:
        """Set the relative scale from the full projected gradient at the initial design."""
        point = self.problem.initial_design
        projected, _ = _projected_gradient(self.gradient(point), point, self.bounds)
        return max(1.0, float(np.linalg.norm(projected, ord=np.inf)))

    def qualify(
        self, point: FloatArray, scale: float, gradient_tolerance: float
    ) -> tuple[OptimizationStatus, float]:
        """Check a fresh full gradient. A denied pass raises EvaluationBudgetExceededError."""
        rows = self._evaluate("gradient", point, None)
        threshold = gradient_tolerance * scale
        gradient = np.empty_like(point)
        for i, column in enumerate(rows.T):
            mean = _mean(column)
            # Summation and division can each round. Resolve close comparisons
            # from the same rows, without spending a second gradient pass.
            if mean == 0.0 or abs(abs(mean) - threshold) <= 4 * math.ulp(mean):
                nonzero = column[column != 0.0]
                if nonzero.size:
                    total = sum((Fraction(float(x)) for x in nonzero), Fraction())
                    exact = total / column.size
                    mean = float(exact)
                    if exact and mean == 0.0:
                        return OptimizationStatus.NUMERICAL_ERROR, math.inf
                    # Preserve the verdict when the nearest float is the cutoff.
                    if abs(mean) == threshold and abs(exact) > threshold:
                        mean = math.copysign(math.nextafter(threshold, math.inf), mean)
            gradient[i] = mean
        projected, _ = _projected_gradient(gradient, point, self.bounds)
        norm = float(np.linalg.norm(projected, ord=np.inf))
        if not math.isfinite(norm) or not math.isfinite(threshold):
            return OptimizationStatus.NUMERICAL_ERROR, norm
        if norm <= threshold:
            return OptimizationStatus.CONVERGED, norm
        return OptimizationStatus.STALLED, norm
