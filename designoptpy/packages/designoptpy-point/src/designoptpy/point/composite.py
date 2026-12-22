# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Composite objectives and proximal operators for nonsmooth minimization.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The objective is ``f(x) + g(x)``. The smooth term f has a Lipschitz continuous gradient.
The nonsmooth term g is closed and convex. It is finite somewhere and never minus infinity.
For step h, the proximal operator minimizes ``g(z) + ||z - v||² / (2 h)`` over z.
The quadratic gives a unique minimizer. An indicator function is zero on its set and
positive infinity elsewhere. Its proximal operator projects v onto the set.

With ``v = x - h ∇f(x)``, the proximal operator minimizes a quadratic model of f plus g.
The gradient mapping ``(x - prox(v, h)) / h`` vanishes exactly when ``-∇f(x)`` is a
subgradient of g at x. This means the affine function through g(x) with slope ``-∇f(x)``
lies below g everywhere. This condition proves minimality when f is convex.

A design box adds its indicator to g. The proximal operator must solve the combined problem.
Clipping a general proximal result can change the minimizer when g couples coordinates.

Examples
--------
>>> from functools import partial
>>> import numpy as np
>>> from designoptpy.point.composite import CompositeProblem, prox_l1
>>> from designoptpy.point.problem import Bounds
>>> box = Bounds([0., -2.], [1., 2.])
>>> problem = CompositeProblem(
...     lambda x: 0.5 * np.sum(x**2, axis=1), lambda x: x,
...     partial(prox_l1, bounds=box), lambda x: np.sum(np.abs(x), axis=1),
...     np.array([0., 0.]), box,
... )
>>> problem.prox(np.array([[3., -1.5]]), 0.5)
array([[ 1., -1.]])
>>> problem.objective([[1., -1.]])
array([3.])
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    OptimizationProblem,
    PenalizedObjectiveValues,
    _as_real_scalar,
    as_points,
)
from designoptpy.point.results import EvaluationBudgetExceededError, EvaluationCounts


def _positive_step(step: float) -> float:
    """Check the quadratic weight shared by all proximal operators."""
    step = _as_real_scalar(step, name="step")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive.")
    return step


class _LostShrinkageError(FloatingPointError):
    """A positive L1 threshold made no representable change along a free direction."""


def prox_l1(
    v: ArrayLike, step: float, *, weight: float = 1.0, bounds: Bounds | None = None
) -> FloatArray:
    """Apply soft thresholding for the weighted L1 norm, optionally inside a box.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    v : array_like
        Finite vector or matrix with one design per row.
    step : float
        Positive finite step.
    weight : float, default=1.0
        Finite nonnegative multiplier of the sum of absolute coordinates.
    bounds : Bounds | None, default=None
        Optional box with one interval per variable.

    Returns
    -------
    FloatArray
        Design rows with magnitudes reduced by ``step * weight`` down to zero, then clipped.

    Raises
    ------
    TypeError, ValueError
        Invalid array, scalar or bounds.
    FloatingPointError
        A nonzero reduction rounds away where the box permits movement toward zero.

    Notes
    -----
    The weighted L1 norm separates by coordinate. Each one-dimensional convex minimum
    moves to the nearest interval endpoint if it lies outside the interval.
    """
    step = _positive_step(step)
    weight = _as_real_scalar(weight, name="weight")
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("weight must be finite and nonnegative.")
    if bounds is not None and not isinstance(bounds, Bounds):
        raise TypeError("bounds must be Bounds or None.")
    rows = as_points(v, name="v")
    shrunk = np.sign(rows) * np.maximum(np.abs(rows) - step * weight, 0.0)
    result = shrunk if bounds is None else bounds.clip(shrunk)
    if weight > 0.0:
        lost = (result == rows) & (rows != 0.0)
        if bounds is not None:
            lost &= np.where(rows > 0.0, rows > bounds.lower, rows < bounds.upper)
        if np.any(lost):
            raise _LostShrinkageError("The L1 reduction is too small to represent.")
    return result


def prox_box(v: ArrayLike, step: float, *, bounds: Bounds) -> FloatArray:
    """Project onto a closed box for its indicator function.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    v : array_like
        Finite vector or matrix with one design per row.
    step : float
        Positive finite step. The projection is independent of its value.
    bounds : Bounds
        One closed interval per variable.

    Returns
    -------
    FloatArray
        Clipped design rows.

    Raises
    ------
    TypeError, ValueError
        Invalid array, step or bounds.
    """
    _positive_step(step)
    if not isinstance(bounds, Bounds):
        raise TypeError("bounds must be Bounds.")
    return bounds.clip(v)


def prox_nonnegative(v: ArrayLike, step: float) -> FloatArray:
    """Project onto the nonnegative orthant for its indicator function.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    v : array_like
        Finite vector or matrix with one design per row.
    step : float
        Positive finite step. The projection is independent of its value.

    Returns
    -------
    FloatArray
        Design rows with negative coordinates set to zero.

    Raises
    ------
    TypeError, ValueError
        Invalid array or step.
    """
    _positive_step(step)
    return np.maximum(as_points(v, name="v"), 0.0)


def _outside_ball(rows: FloatArray, radius: float) -> BoolArray:
    """Check both the common norm used in indicators and an overflow-safe norm."""
    outside = np.hypot.reduce(rows, axis=1) > radius
    # Squaring tiny coordinates can leave too few significant bits to judge the radius.
    if radius < np.sqrt(np.finfo(np.float64).tiny * rows.shape[1]):
        return np.asarray(outside, dtype=bool)
    norm = np.linalg.norm(rows, axis=1)
    return np.asarray(outside | (np.isfinite(norm) & (norm > radius)), dtype=bool)


def prox_l2_ball(v: ArrayLike, step: float, *, radius: float = 1.0) -> FloatArray:
    """Project onto a closed Euclidean ball about zero for its indicator function.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    v : array_like
        Finite vector or matrix with one design per row.
    step : float
        Positive finite step. The projection is independent of its value.
    radius : float, default=1.0
        Finite nonnegative radius.

    Returns
    -------
    FloatArray
        Design rows. Each point outside the ball moves radially to its boundary.

    Raises
    ------
    TypeError, ValueError
        Invalid array, step or radius.
    """
    _positive_step(step)
    radius = _as_real_scalar(radius, name="radius")
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("radius must be finite and nonnegative.")
    rows = as_points(v, name="v").copy()
    # Normalize the direction before restoring the radius. Even a finite row can have
    # a norm larger than the largest representable number.
    with np.errstate(over="ignore", under="ignore"):
        outside = _outside_ball(rows, radius)
        if np.any(outside):
            directions = rows[outside]
            directions /= np.max(np.abs(directions), axis=1, keepdims=True)
            directions /= np.hypot.reduce(directions, axis=1, keepdims=True)
            projected = radius * directions
            # A rounded boundary point can give an infinite indicator. Move only those
            # points inward by one representable number per coordinate until they fit.
            excess = _outside_ball(projected, radius)
            while np.any(excess):
                projected[excess] = np.nextafter(projected[excess], 0.0)
                excess[excess] = _outside_ball(projected[excess], radius)
            rows[outside] = projected
    return rows


@dataclass(frozen=True, slots=True, eq=False)
class CompositeProblem(ImmutableArrayRecord):
    """Minimize a smooth function plus a convex term with a known proximal operator.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    smooth : callable
        Maps finite design rows of shape (n, d) to finite values of f, shape (n,).
    smooth_gradient : callable
        Maps the same rows to finite gradients of f, shape (n, d).
    prox : callable
        ``prox(v, step)`` takes finite rows of shape (n, d) and a positive finite scalar.
        The input can lie outside the box. The output must have the same shape and contain
        finite minimizers for g including the box indicator. The solver rejects a result
        outside the box. It cannot verify that the callback minimizes the proximal objective.
    nonsmooth_value : callable
        Maps design rows to values of g, shape (n,). Positive infinity excludes a design
        from the domain. The other values must be finite. Both f and g must support
        evaluations throughout the box, including extrapolated designs.
    initial_design : FloatArray
        One finite nonempty design inside the box. Stored as a vector.
    bounds : Bounds | None, default=None
        Optional closed box. The objective is positive infinity outside it.
    evaluation_budget : EvaluationBudget | None, default=None
        Optional cap on composite objective rows. A paired evaluation of f and g costs
        one row. Gradient and proximal calls count separately in ``gradient`` and
        ``subproblems`` and spend no objective rows.

    Raises
    ------
    TypeError
        A callback is missing or not callable, or the bounds or budget have the wrong type.
    ValueError
        The starting design is invalid or incompatible with the box.
    """

    smooth: Callable[[FloatArray], FloatArray]
    smooth_gradient: Callable[[FloatArray], FloatArray]
    prox: Callable[[FloatArray, float], FloatArray]
    nonsmooth_value: Callable[[FloatArray], FloatArray]
    initial_design: FloatArray
    bounds: Bounds | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Validate the contract without invoking any callback."""
        for name in ("smooth", "smooth_gradient", "prox", "nonsmooth_value"):
            if not callable(getattr(self, name)):
                raise TypeError(f"{name} must be callable.")
        if self.bounds is not None and not isinstance(self.bounds, Bounds):
            raise TypeError("bounds must be Bounds or None.")
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        rows = as_points(self.initial_design, name="initial_design")
        if rows.shape[0] != 1 or rows.shape[1] == 0:
            raise ValueError("initial_design must contain exactly one nonempty design.")
        if self.bounds is not None and (
            self.bounds.dimension != rows.shape[1] or not self.bounds.contains(rows)[0]
        ):
            raise ValueError("initial_design must match and lie inside bounds.")
        object.__setattr__(self, "initial_design", rows[0])
        ImmutableArrayRecord.__post_init__(self)

    @property
    def design_bounds(self) -> Bounds:
        """Return the supplied bounds or infinite limits in each coordinate."""
        if self.bounds is not None:
            return self.bounds
        d = self.initial_design.size
        return Bounds(np.full(d, -np.inf), np.full(d, np.inf))

    def _values(self, rows: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Check paired objective rows inside the box and preserve domain exclusions."""
        smooth = as_float_array(self.smooth(rows.copy()), name="smooth").copy()
        if smooth.shape != (len(rows),) or not np.all(np.isfinite(smooth)):
            raise ValueError("smooth must be finite with shape (n_samples,).")
        term = as_float_array(self.nonsmooth_value(rows.copy()), name="nonsmooth_value")
        if term.shape != smooth.shape or np.any(np.isnan(term) | np.isneginf(term)):
            raise ValueError("nonsmooth_value must be finite or +inf with shape (n_samples,).")
        with np.errstate(over="ignore"):
            if np.any(np.isfinite(term) & ~np.isfinite(smooth + term)):
                raise ValueError("The sum of finite smooth and nonsmooth_value terms overflowed.")
        return smooth, term

    def objective(self, points: ArrayLike) -> FloatArray:
        """Return the composite objective of each row outside the solver budget.

        Parameters
        ----------
        points : array_like
            Finite vector or design rows with the width of the starting design.

        Returns
        -------
        FloatArray
            Values of f plus g, shape (n,). Rows outside the box give positive infinity
            without a callback.

        Raises
        ------
        TypeError, ValueError
            Invalid designs or callback outputs, or the sum of finite terms overflows.
        """
        rows = as_points(points, dimension=self.initial_design.size)
        inside = self.design_bounds.contains(rows)
        values = np.full(len(rows), np.inf)
        if np.any(inside):
            smooth, term = self._values(rows[inside])
            values[inside] = smooth + term
        return values

    def _merit(self, rows: FloatArray) -> PenalizedObjectiveValues:
        """Preserve positive infinity in the scalar evaluator."""
        return PenalizedObjectiveValues(self.objective(rows))

    def to_optimization_problem(self) -> OptimizationProblem:
        """Build the scalar problem used by result inspection and plotting.

        Returns
        -------
        OptimizationProblem
            Same sum, starting design, box and budget. The scalar interface omits derivatives
            and the proximal operator.
        """
        return OptimizationProblem(
            self._merit,
            self.initial_design,
            self.design_bounds,
            evaluation_budget=self.evaluation_budget,
        )


class _CompositeEvaluator:
    """Evaluate one design at a time and account for all callback work."""

    def __init__(self, problem: CompositeProblem, max_evaluations: int | None = None) -> None:
        self.problem = problem
        budget = problem.evaluation_budget
        self.row_limit = None if budget is None else budget.total
        if max_evaluations is not None:
            limit = validate_integer(max_evaluations, "max_evaluations", minimum=0)
            self.row_limit = limit if self.row_limit is None else min(limit, self.row_limit)
        self.objective_evaluations = 0
        self.gradient_evaluations = 0
        self.prox_evaluations = 0

    def _row(self, point: FloatArray, *, in_box: bool = True) -> FloatArray:
        """Check the width, finiteness and domain before counting a call."""
        row = as_points(point, dimension=self.problem.initial_design.size)
        if len(row) != 1:
            raise ValueError("Expected one design.")
        bounds = self.problem.bounds
        if in_box and bounds is not None and not bounds.contains(row)[0]:
            raise ValueError("Design must lie inside bounds.")
        return row

    def values(self, point: FloatArray) -> tuple[float, float]:
        """Reserve one row before calling either term of the objective."""
        row = self._row(point)
        if self.row_limit is not None and self.objective_evaluations >= self.row_limit:
            work = {"objective": self.objective_evaluations, "constraints": 0}
            raise EvaluationBudgetExceededError("objective", 1, work, work)
        self.objective_evaluations += 1
        smooth, term = self.problem._values(row)
        return float(smooth[0]), float(term[0])

    def gradient(self, point: FloatArray) -> FloatArray:
        """Return one checked smooth gradient vector."""
        row = self._row(point)
        self.gradient_evaluations += 1
        gradient = as_float_array(self.problem.smooth_gradient(row.copy()), name="smooth_gradient")
        if gradient.shape != row.shape or not np.all(np.isfinite(gradient)):
            raise ValueError("smooth_gradient must be finite with shape (n_samples, n_variables).")
        return np.array(gradient[0], dtype=np.float64, copy=True)

    def prox(self, v: FloatArray, step: float) -> FloatArray:
        """Check the proximal result without altering it."""
        row = self._row(v, in_box=False)
        step = _positive_step(step)
        self.prox_evaluations += 1
        result = as_float_array(self.problem.prox(row.copy(), step), name="prox")
        if result.shape != row.shape or not np.all(np.isfinite(result)):
            raise ValueError("prox must be finite with shape (n_samples, n_variables).")
        if self.problem.bounds is not None and not self.problem.bounds.contains(result)[0]:
            raise ValueError("prox must include the box indicator and return a design in bounds.")
        return np.array(result[0], dtype=np.float64, copy=True)

    def mapping_norm(self, point: FloatArray, gradient: FloatArray, step: float) -> float:
        """Measure the Euclidean gradient mapping at the accepted point.

        A nonzero gradient step can round away before the proximal call. In that case
        an apparent fixed point cannot establish stationarity.
        """
        step = _positive_step(step)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            shifted = point - step * gradient
            if not np.all(np.isfinite(shifted)) or np.any((shifted == point) & (gradient != 0)):
                return np.inf
        try:
            trial = self.prox(shifted, step)
        except _LostShrinkageError:
            return np.inf
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mapping = (point - trial) / step
            if not np.all(np.isfinite(mapping)) or np.any((point != trial) & (mapping == 0)):
                return np.inf
            return float(np.hypot.reduce(mapping))

    def feasible(self, point: FloatArray, objective_value: float) -> bool | None:
        """Qualify the accepted observation without spending another objective row."""
        if np.isnan(objective_value):
            return None
        return bool(np.isfinite(objective_value) and self.problem.design_bounds.contains(point)[0])

    def counts(self) -> EvaluationCounts:
        """Return work including all rejected trials and stationarity checks."""
        return EvaluationCounts(
            objective=self.objective_evaluations,
            objective_batches=self.objective_evaluations,
            gradient=self.gradient_evaluations,
            subproblems=self.prox_evaluations,
            constraint_batches=0,
        )
