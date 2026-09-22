"""Shared coefficient-form linear and quadratic program inputs.

LinearProgram represents c.T*x + constant; QuadraticProgram represents
x.T*Q*x + c.T*x + constant, with Hessian Q + Q.T. Constraint rows use
A*x <= b and E*x = d. Native methods and external solver adapters share
these validated models without importing one another.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.coefficients import (
    ProgramCoefficients,
)
from designopt.point.problem import Bounds, FloatArray


def _matrix(value: object | None, columns: int) -> FloatArray:
    """Coerce an optional coefficient matrix to the requested column count."""
    if value is None:
        return np.empty((0, columns), dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, columns), dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError("constraint matrix has incompatible shape.")
    if not np.all(np.isfinite(array)):
        raise ValueError("constraint coefficients must be finite.")
    return array


def _rhs(value: object | None, rows: int) -> FloatArray:
    """Coerce a right-hand-side vector and validate its row count."""
    if value is None:
        array = np.empty(0, dtype=np.float64)
    else:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != rows:
        raise ValueError("constraint right-hand side has incompatible shape.")
    if not np.all(np.isfinite(array)):
        raise ValueError("constraint coefficients must be finite.")
    return array


@dataclass(frozen=True, slots=True)
class LinearProgram(ImmutableArrayRecord):
    """A bounded linear program ``linear @ x + constant``.

    Attributes
    ----------
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model.
    bounds : Bounds
        Closed lower/upper variable bounds; infinite endpoints are allowed for LPs.
    inequality_matrix : FloatArray | None
        Affine inequality rows A in A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand sides b of affine inequalities.
    equality_matrix : FloatArray | None
        Affine equality rows Aeq in Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand sides beq of affine equalities.
    """

    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None

    @classmethod
    def from_coefficients(cls, coefficients: ProgramCoefficients, bounds: Bounds) -> LinearProgram:
        """Construct an affine program from the standard coefficient record.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Standard-form objective and affine constraints; quadratic must be absent.
        bounds : Bounds
            Variable bounds with the coefficient model's dimension.

        Returns
        -------
        LinearProgram
            Independently owned linear coefficients and residual constraints.
        """
        if coefficients.quadratic is not None:
            raise ValueError("quadratic coefficients require QuadraticProgram.from_coefficients.")
        return cls(
            coefficients.linear,
            coefficients.constant,
            bounds,
            coefficients.inequality,
            coefficients.inequality_bound,
            coefficients.equality,
            coefficients.equality_bound,
        )

    def __post_init__(self) -> None:
        linear = np.asarray(self.linear, dtype=np.float64).reshape(-1)
        if linear.size != self.bounds.dimension:
            raise ValueError("linear objective and bounds have incompatible dimensions.")
        if not np.all(np.isfinite(linear)) or not np.isfinite(self.constant):
            raise ValueError("linear and constant coefficients must be finite.")
        inequality = _matrix(self.inequality_matrix, linear.size)
        equality = _matrix(self.equality_matrix, linear.size)
        object.__setattr__(self, "linear", linear.copy())
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(self, "inequality_rhs", _rhs(self.inequality_rhs, inequality.shape[0]))
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(self, "equality_rhs", _rhs(self.equality_rhs, equality.shape[0]))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class QuadraticProgram(ImmutableArrayRecord):
    """A bounded quadratic program ``x.T @ quadratic @ x + linear @ x + constant``.

    Attributes
    ----------
    quadratic : FloatArray
        Coefficients of x.T @ Q @ x; the symmetric part must be positive semidefinite.
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model.
    bounds : Bounds
        Closed lower/upper variable bounds; infinite endpoints are allowed for LPs.
    inequality_matrix : FloatArray | None
        Affine inequality rows A in A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand sides b of affine inequalities.
    equality_matrix : FloatArray | None
        Affine equality rows Aeq in Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand sides beq of affine equalities.
    """

    quadratic: FloatArray
    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None

    @classmethod
    def from_coefficients(
        cls, coefficients: ProgramCoefficients, bounds: Bounds
    ) -> QuadraticProgram:
        """Convert standard half-quadratic coefficients without a factor-of-two ambiguity.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Objective uses ``0.5 * x.T @ Q @ x``. Missing Q is a zero Hessian.
        bounds : Bounds
            Variable bounds with the coefficient model's dimension.

        Returns
        -------
        QuadraticProgram
            Equivalent ``x.T @ quadratic @ x`` model with half the input Q.
        """
        quadratic = (
            np.zeros((bounds.dimension, bounds.dimension))
            if coefficients.quadratic is None
            else 0.5 * coefficients.quadratic
        )
        return cls(
            quadratic,
            coefficients.linear,
            coefficients.constant,
            bounds,
            coefficients.inequality,
            coefficients.inequality_bound,
            coefficients.equality,
            coefficients.equality_bound,
        )

    def __post_init__(self) -> None:
        quadratic = np.asarray(self.quadratic, dtype=np.float64)
        linear = np.asarray(self.linear, dtype=np.float64).reshape(-1)
        dimension = self.bounds.dimension
        if not np.all(np.isfinite(quadratic)):
            raise ValueError("quadratic coefficients must be finite.")
        if quadratic.shape != (dimension, dimension) or linear.size != dimension:
            raise ValueError("quadratic objective and bounds have incompatible dimensions.")
        if not np.all(np.isfinite(linear)) or not np.isfinite(self.constant):
            raise ValueError("linear and constant coefficients must be finite.")
        symmetric = 0.5 * (quadratic + quadratic.T)
        if np.min(np.linalg.eigvalsh(symmetric)) < -1e-12 * max(
            1.0, np.linalg.norm(symmetric, ord=2)
        ):
            raise ValueError("quadratic symmetric part must be positive semidefinite.")
        inequality = _matrix(self.inequality_matrix, dimension)
        equality = _matrix(self.equality_matrix, dimension)
        object.__setattr__(self, "quadratic", quadratic.copy())
        object.__setattr__(self, "linear", linear.copy())
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(self, "inequality_rhs", _rhs(self.inequality_rhs, inequality.shape[0]))
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(self, "equality_rhs", _rhs(self.equality_rhs, equality.shape[0]))
        ImmutableArrayRecord.__post_init__(self)


def _constraints(
    program: LinearProgram | QuadraticProgram,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return normalized constraint arrays established by the dataclass constructor."""

    inequality_matrix = program.inequality_matrix
    inequality_rhs = program.inequality_rhs
    equality_matrix = program.equality_matrix
    equality_rhs = program.equality_rhs
    if (
        inequality_matrix is None
        or inequality_rhs is None
        or equality_matrix is None
        or equality_rhs is None
    ):
        raise RuntimeError("program constraint arrays were not normalized.")
    return inequality_matrix, inequality_rhs, equality_matrix, equality_rhs
