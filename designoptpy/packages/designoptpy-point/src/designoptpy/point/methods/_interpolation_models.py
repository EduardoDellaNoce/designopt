# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Interpolation models for derivative-free trust-region methods.

An affine model fits a simplex. A quadratic needs more points to determine
the curvature. When several quadratic models interpolate the observations,
Powell's update chooses the smallest change in Hessian Frobenius norm.
This norm counts each off-diagonal entry twice in the sum of squares. We
therefore store each distinct off-diagonal entry multiplied by sqrt(2).
The Euclidean norm of these coefficients is the Frobenius norm.

Write the interpolation equations as A u + B v = f. The columns of A
represent the constant and gradient. B holds the quadratic terms and v
represents the Hessian change. We first remove the previous curvature
from f. Projection onto the orthogonal complement of A removes u. The
shortest solution of the projected equations gives v. The remaining
equations give u. A must have full column rank and the projected equations
must be independent. A single scale for all coordinates preserves the
minimum-norm choice. Moving the origin close to the samples limits
cancellation when evaluating the polynomial.

Fitting the identity matrix gives the Lagrange polynomials. Each is one
at its own sample and zero at all others. Large absolute values amplify
observation errors. The largest such value over a ball measures the
poisedness of the set. A geometry step seeks a replacement where the
chosen polynomial has its largest magnitude. The caller handles bounds,
constraints and observations. Geometry alone gives no convergence test.

References
----------
Powell (2002, 2006, 2009), UOBYQA, NEWUOA and BOBYQA.
Conn, Scheinberg and Vicente (2009), Introduction to Derivative-Free
Optimization, chapters 3-6 and 11.

Examples
--------
>>> import numpy as np
>>> samples = np.array([[0.0], [1.0], [-1.0]])
>>> models = _InterpolationSet(samples, samples[0])
>>> model = models.fit(np.array([1.0, 4.0, 0.0]))
>>> model.value(np.array([2.0]))
9.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods._more_sorensen import _more_sorensen_step


@dataclass(frozen=True, slots=True, eq=False)
class _Polynomial:
    """Scalar model with its value, gradient and Hessian at the origin."""

    origin: FloatArray
    constant: float
    gradient: FloatArray
    hessian: FloatArray

    def change(self, step: FloatArray) -> float:
        """Return the predicted change from the origin without subtracting two values."""
        with np.errstate(over="raise", invalid="raise"):
            return float(step @ (self.gradient + 0.5 * (self.hessian @ step)))

    def value(self, point: FloatArray) -> float:
        """Evaluate the model at an absolute point."""
        with np.errstate(over="raise", invalid="raise"):
            return float(np.add(self.constant, self.change(point - self.origin)))

    def shifted(self, origin: FloatArray) -> _Polynomial:
        """Express the same polynomial about another origin."""
        with np.errstate(over="raise", invalid="raise"):
            gradient = self.gradient + self.hessian @ (origin - self.origin)
            return _Polynomial(origin.copy(), self.value(origin), gradient, self.hessian)


def _quadratic_terms(offsets: FloatArray) -> FloatArray:
    """Return B with diagonal terms first, then the strict upper triangle."""
    i, j = np.triu_indices(offsets.shape[1], k=1)
    return np.column_stack((0.5 * offsets**2, offsets[:, i] * offsets[:, j] / np.sqrt(2.0)))


def _hessians(packed: FloatArray, dimension: int) -> FloatArray:
    """Unpack one symmetric matrix per column, with the column index last."""
    matrices = np.zeros((dimension, dimension, packed.shape[1]))
    if packed.size:
        diagonal = np.arange(dimension)
        matrices[diagonal, diagonal] = packed[:dimension]
        i, j = np.triu_indices(dimension, k=1)
        matrices[i, j] = matrices[j, i] = packed[dimension:] / np.sqrt(2.0)
    return matrices


def _cardinals(offsets: FloatArray) -> FloatArray:
    """Fit all unit data vectors together or reject a numerically dependent set."""
    count, dimension = offsets.shape
    affine = np.column_stack((np.ones(count), offsets))
    rows = affine
    if count > dimension + 1:
        quadratic = _quadratic_terms(offsets)
        rows = np.column_stack((affine, quadratic))

    identity = np.eye(count)
    tolerance = np.finfo(float).eps * rows.shape[1]
    try:
        if count == rows.shape[1]:
            coefficients = np.linalg.solve(rows, identity)
        else:
            # The last columns of Q span the left null space of A.
            basis, triangular = np.linalg.qr(affine, mode="complete")
            null = basis[:, dimension + 1 :]
            projected = null.T @ quadratic
            curvature, _, rank, singular = np.linalg.lstsq(projected, null.T, rcond=None)
            if rank != null.shape[1] or singular[-1] <= tolerance:
                raise FloatingPointError("Dependent quadratic interpolation conditions.")
            residual = identity - quadratic @ curvature
            linear = np.linalg.solve(
                triangular[: dimension + 1], basis[:, : dimension + 1].T @ residual
            )
            coefficients = np.vstack((linear, curvature))
    except np.linalg.LinAlgError as error:
        raise FloatingPointError("The interpolation set lost rank.") from error
    if (
        not np.isfinite(coefficients).all()
        or np.max(np.abs(coefficients)) * tolerance >= 1
        or np.max(np.abs(rows @ coefficients - identity)) > np.sqrt(tolerance)
    ):
        raise FloatingPointError("The interpolation set is numerically singular.")
    return coefficients


class _InterpolationSet:
    """Keep scaled Lagrange coefficients for one set of absolute sample points.

    For n coordinates, n + 1 points select a linear model. More points
    select a quadratic, up to (n + 1)(n + 2)/2. Each fit reuses the same
    coefficients, including fits of different constraints on a simplex.
    Derivatives in the original coordinates must fit in double precision.

    Parameters
    ----------
    points : FloatArray, shape (m, n)
        Finite designs, one per row.
    origin : FloatArray, shape (n,)
        Finite center of the trust region.

    Raises
    ------
    ValueError
        A shape, sample count or input value is invalid.
    FloatingPointError
        Rank loss or numerical range prevents a reliable interpolation.
    """

    def __init__(
        self,
        points: FloatArray,
        origin: FloatArray,
        *,
        _coefficients: FloatArray | None = None,
        _age: int = 0,
    ) -> None:
        self.points = np.array(points, dtype=float, copy=True)
        self.origin = np.array(origin, dtype=float, copy=True)
        if self.points.ndim != 2 or self.origin.shape != (self.points.shape[1],):
            raise ValueError("Expected points of shape (m, n) and origin of shape (n,).")
        count, dimension = self.points.shape
        full = (dimension + 1) * (dimension + 2) // 2
        if not dimension or not dimension + 1 <= count <= full:
            raise ValueError("Invalid number of interpolation points or coordinates.")
        if not np.isfinite(self.points).all() or not np.isfinite(self.origin).all():
            raise ValueError("Interpolation points and origin must be finite.")
        self.points.flags.writeable = self.origin.flags.writeable = False
        self._underdetermined = dimension + 1 < count < full
        self._age = _age
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            differences = self.points - self.origin
            self._scale = np.max(np.abs(differences))
            if self._scale == 0:
                raise FloatingPointError("The interpolation points coincide.")
            self._offsets = differences / self._scale
            self._coefficients = (
                _cardinals(self._offsets) if _coefficients is None else _coefficients
            )

    def _polynomial(self, coefficients: FloatArray) -> _Polynomial:
        """Restore derivatives in the original coordinates."""
        n = self.origin.size
        # A Hessian that underflows to zero can erase a whole unit
        # difference in the data when the sample spacing is very large.
        with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
            gradient = coefficients[1 : n + 1] / self._scale
            hessian = _hessians(coefficients[n + 1 :, None], n)[:, :, 0]
            hessian = hessian / self._scale / self._scale
        return _Polynomial(self.origin, float(coefficients[0]), gradient, hessian)

    def fit(self, values: FloatArray, previous_hessian: FloatArray | None = None) -> _Polynomial:
        """Interpolate scalar values with minimum change from a symmetric Hessian.

        The reference Hessian defaults to zero. A fully determined model
        is independent of this reference. A simplex always gives zero curvature.
        """
        n = self.origin.size
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.points),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite value per interpolation point.")
        if previous_hessian is not None and (
            previous_hessian.shape != (n, n)
            or not np.isfinite(previous_hessian).all()
            or not np.array_equal(previous_hessian, previous_hessian.T)
        ):
            raise ValueError("previous_hessian must be finite, symmetric and match the dimension.")

        # Subtract a common level first. A large constant should not leak
        # through rounding into the gradient or curvature.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            residual = values - values[0]
            if self._underdetermined and previous_hessian is not None:
                steps = self.points - self.origin
                residual -= 0.5 * np.sum(steps * (steps @ previous_hessian), axis=1)
            coefficients = self._coefficients @ residual
            coefficients[0] += values[0]
            model = self._polynomial(coefficients)
            if self._underdetermined and previous_hessian is not None:
                model.hessian[:] += previous_hessian
                # Subtracting much larger curvature can erase the observations.
                # Check the restored model on the scale of the original values.
                slopes = model.gradient + 0.5 * (steps @ model.hessian)
                predicted = model.constant + np.sum(steps * slopes, axis=1)
                tolerance = np.sqrt(np.finfo(float).eps) * np.max(np.abs(values))
                if np.max(np.abs(predicted - values)) > tolerance:
                    raise FloatingPointError("The restored model lost interpolation accuracy.")
            return model

    def lagrange(self, index: int) -> _Polynomial:
        """Return the polynomial for unit data at row index and zero elsewhere."""
        return self._polynomial(self._coefficients[:, index])

    def lagrange_values(self, point: FloatArray) -> FloatArray:
        """Evaluate every Lagrange polynomial at one absolute point."""
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            step = (point - self.origin) / self._scale
            n = self.origin.size
            values: FloatArray = self._coefficients[0] + step @ self._coefficients[1 : n + 1]
            if len(self.points) > n + 1:
                values += _quadratic_terms(step[None, :])[0] @ self._coefficients[n + 1 :]
            return values

    def denominators(self, point: FloatArray) -> FloatArray:
        """Return Powell's replacement denominators for the candidate point.

        Entry i is L_i(point)**2 + alpha_i * beta. With our packed
        Hessians V, alpha_i = ||V_i||**2 and beta = ||b - B.T @ L||**2.
        Here b is the candidate's quadratic row. This residual measures
        the new curvature information. Powell's half-squared dot product
        kernel halves alpha and doubles beta, leaving their product unchanged.
        Linear and fully determined models have no extra curvature direction.
        """
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            values = self.lagrange_values(point)
            result = values**2
            if self._underdetermined:
                step = (point - self.origin) / self._scale
                residual = _quadratic_terms(step[None, :])[0]
                residual -= _quadratic_terms(self._offsets).T @ values
                curvature = self._coefficients[self.origin.size + 1 :]
                result += (residual @ residual) * np.sum(curvature**2, axis=0)
            return result

    def shifted(self, origin: FloatArray) -> _InterpolationSet:
        """Recenter the cardinal polynomials without changing the sample points."""
        return self._recenter(self.points, origin, self._coefficients)

    def replace(
        self, index: int, point: FloatArray, origin: FloatArray | None = None
    ) -> _InterpolationSet:
        """Replace one row and optionally move the center.

        For a square interpolation system, subtract multiples of the
        displaced cardinal to restore all unit conditions. This costs
        O(n**4) for a full quadratic. Rebuild after a full set of updates
        to limit drift. A partial quadratic needs a new minimum-norm basis.
        """
        points = self.points.copy()
        points[index] = point
        if origin is None:
            origin = self.origin
        if self._underdetermined or self._age + 1 >= len(points):
            return _InterpolationSet(points, origin)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            values = self.lagrange_values(point)
            pivot = values[index]
            # An unreliable pivot can hide a duplicate or a rank loss.
            if abs(pivot) <= np.sqrt(np.finfo(float).eps) * max(1.0, np.max(np.abs(values))):
                return _InterpolationSet(points, origin)
            values[index] -= 1.0
            correction = np.outer(self._coefficients[:, index] / pivot, values)
            return self._recenter(points, origin, self._coefficients - correction)

    def _recenter(
        self, points: FloatArray, origin: FloatArray, coefficients: FloatArray
    ) -> _InterpolationSet:
        """Translate and rescale every column of the coefficient matrix."""
        if self._age + 1 >= len(points):
            return _InterpolationSet(points, origin)
        n = self.origin.size
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            step = (origin - self.origin) / self._scale
            ratio = np.max(np.abs(points - origin)) / self._scale
            shifted = coefficients.copy()
            gradients = coefficients[1 : n + 1]
            shifted[0] += step @ gradients
            if len(points) > n + 1:
                hessians = _hessians(coefficients[n + 1 :], n)
                changes = np.einsum("ijk,j->ik", hessians, step)
                shifted[0] += 0.5 * (step @ changes)
                shifted[1 : n + 1] += changes
                shifted[n + 1 :] *= ratio**2
            shifted[1 : n + 1] *= ratio
            if np.max(np.abs(shifted)) * np.sqrt(np.finfo(float).eps) >= 1:
                return _InterpolationSet(points, origin)
            return _InterpolationSet(points, origin, _coefficients=shifted, _age=self._age + 1)

    def _extremum(self, index: int, radius: float) -> tuple[FloatArray, float]:
        """Maximize the absolute cardinal on the ball by testing both signs."""
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Solve on the unit ball in scaled coordinates. Even a very
            # small radius then gives an ordinary step in the ball solver.
            ratio = radius / self._scale
            n = self.origin.size
            coefficients = self._coefficients[:, index]
            gradient = coefficients[1 : n + 1] * ratio
            hessian = _hessians(coefficients[n + 1 :, None], n)[:, :, 0] * ratio * ratio
            constant = coefficients[0]
            if len(self.points) == n + 1:
                length = np.hypot.reduce(gradient)
                direction = gradient / length
                if constant < 0:
                    direction = -direction
                return radius * direction, float(abs(constant) + length)
            best_step = np.zeros(n)
            best_value = abs(constant)
            for sign in (-1.0, 1.0):
                step = _more_sorensen_step(sign * hessian, sign * gradient, 1.0).step
                value = abs(constant + step @ (gradient + 0.5 * (hessian @ step)))
                if value > best_value:
                    best_step, best_value = step, value
            return radius * best_step, float(best_value)

    def geometry_point(self, index: int, radius: float) -> FloatArray:
        """Return an absolute maximizer of the chosen cardinal's magnitude on the ball."""
        step, _ = self._extremum(index, radius)
        with np.errstate(over="raise", invalid="raise"):
            point = self.origin + step
            if np.hypot.reduce(point - self.origin) > radius:
                point = np.nextafter(point, self.origin)
            actual = point - self.origin
            length = np.hypot.reduce(actual)
            if length > radius:
                # The ball solve itself can overshoot by several rounding units.
                # Leave room for the coordinate sum and the norm calculation.
                factor = (radius / length) * (1.0 - 4 * step.size * np.finfo(float).eps)
                point = np.nextafter(self.origin + factor * actual, self.origin)
                actual = point - self.origin
                if np.hypot.reduce(actual) > radius:
                    raise FloatingPointError("The geometry step exceeds the radius.")
            if np.hypot.reduce(actual - step) > np.sqrt(np.finfo(float).eps) * radius:
                raise FloatingPointError("Rounding changed the geometry step.")
            return point

    def poisedness(self, radius: float, index: int | None = None) -> float:
        """Return the largest cardinal magnitude on the ball, optionally for one row."""
        if index is not None:
            return self._extremum(index, radius)[1]
        return max(self._extremum(i, radius)[1] for i in range(len(self.points)))
