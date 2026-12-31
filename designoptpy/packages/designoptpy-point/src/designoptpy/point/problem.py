# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimization problems: objective, bounds, constraints, integer variables, and work limit.

Designs are rows. A batch of n designs in d variables is an (n, d) array. Objective and residual
callbacks receive such a batch and return one output row per design, so a model can evaluate many
designs in one call (a vectorized callback). A callback is a function or callable object that a
solver calls.

Constraints are residuals. An inequality residual ``c`` is satisfied when ``c <= tol``, and an
equality residual ``h`` when ``|h| <= tol``. Each constraint source keeps its own tolerance, so a
looser source cannot weaken the rule of a stricter one. Linear constraints are affine (linear
terms plus a constant) and use coefficient arithmetic, so they cost no callback row. Nonlinear
constraints are callbacks.

A design is feasible when it lies inside the closed bounds, every integer variable holds an
integer value, and every residual meets its tolerance. Projection
(:meth:`OptimizationProblem.project`) clips a design to the bounds and rounds its integer
variables. The feasibility check never projects, so it judges the design as supplied.

A scalar given for a per-column or per-variable value applies to every column or variable
(broadcasting).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_output_group,
)
from designoptpy.core.choices import parse_choice

DEFAULT_CONSTRAINT_TOLERANCE = 1e-6
"""Default residual acceptance tolerance of every constraint source.

An inequality residual at most this value, and an equality residual whose magnitude is at most
this value, count as satisfied. A residual record without a source tolerance uses it too.
"""


def _as_real_scalar(value: object, *, name: str) -> float:
    """Return one real scalar as ``float``; the caller decides whether NaN and infinity are valid.

    The check comes before the conversion, so a complex value cannot lose its imaginary part.

    Parameters
    ----------
    value : object
        Real scalar, or an array that holds exactly one real number.
    name : str
        Field name for the error messages.

    Returns
    -------
    float
        The value. NaN and infinities pass unchanged.

    Raises
    ------
    TypeError, ValueError
        ``value`` is complex, not numeric, or holds more or fewer than one value.
    """
    array = as_float_array(value, name=name)
    if array.size != 1:
        raise ValueError(f"{name} must contain one scalar value.")
    return float(array.reshape(-1)[0])


_SCALAR_FLOAT_ANNOTATIONS = frozenset({"float", "float|None", "None|float"})


def _is_scalar_float_annotation(annotation: object, name: str) -> bool:
    """Return whether a field annotation declares a ``float`` or ``float | None`` field.

    The annotation can be text (``from __future__ import annotations``) or a type object. Another
    text spelling of a float-only type, such as ``Optional[float]``, is rejected: that field would
    otherwise skip the real-value check, and a complex input could lose its imaginary part later.

    Parameters
    ----------
    annotation : object
        Field annotation, as text or as a type object.
    name : str
        Field name for the error message.

    Returns
    -------
    bool
        True for a ``float`` or ``float | None`` field; False for other types.

    Raises
    ------
    TypeError
        The text names only ``float`` and ``None`` in an unsupported spelling.
    """
    if not isinstance(annotation, str):
        return annotation is float or annotation == (float | None)
    compact = annotation.replace(" ", "")
    if compact in _SCALAR_FLOAT_ANNOTATIONS:
        return True
    names = set(re.split(r"[|,\[\]]", compact)) - {
        "",
        "Optional",
        "typing.Optional",
        "Union",
        "typing.Union",
    }
    if names and names <= {"float", "None"}:
        raise TypeError(
            f"field {name} has the unsupported scalar annotation {annotation!r}; "
            "write float or float | None."
        )
    return False


def _normalize_real_fields(record: object) -> None:
    """Convert the scalar float and integer fields of a dataclass in place, before domain checks.

    A ``float`` or ``float | None`` field becomes a validated ``float``. A NumPy integer in an
    ``int`` or ``int | None`` field becomes the equal built-in ``int``; a boolean or a float stays
    unchanged for the ``validate_integer`` check of the caller. Array fields and the NaN and
    infinity rules stay with the caller.

    Parameters
    ----------
    record : object
        Dataclass instance during its ``__post_init__``.

    Raises
    ------
    TypeError, ValueError
        A float field holds a complex, nonnumeric, or multi-value input, or uses an unsupported
        annotation.

    Notes
    -----
    A NumPy integer has a fixed width; for example, ``numpy.int8`` holds -128 to 127. Arithmetic
    such as ``max_iterations + 1`` can then wrap around, so a loop limit can become negative and
    skip every iteration. A built-in ``int`` has no fixed width.
    """
    for field in fields(cast(Any, record)):
        if not field.init:
            continue
        value = getattr(record, field.name)
        if _is_scalar_integer_annotation(field.type):
            if isinstance(value, np.integer):
                object.__setattr__(record, field.name, int(value))
            continue
        if not _is_scalar_float_annotation(field.type, field.name):
            continue
        if value is not None:
            object.__setattr__(record, field.name, _as_real_scalar(value, name=field.name))


_SCALAR_INTEGER_ANNOTATIONS = frozenset({"int", "int|None", "None|int"})


def _is_scalar_integer_annotation(annotation: object) -> bool:
    """Return whether a field annotation, as text or type object, is ``int`` or ``int | None``."""
    if not isinstance(annotation, str):
        return annotation is int or annotation == (int | None)
    return annotation.replace(" ", "") in _SCALAR_INTEGER_ANNOTATIONS


class ObjectiveFunction(Protocol):
    """Objective callback: design rows in, one or more objective values per row out.

    When a callback returns several objective columns, the evaluator reduces them to one scalar;
    see :mod:`designoptpy.point.evaluation`.
    """

    def __call__(self, points: FloatArray, /) -> FloatArray | float | PenalizedObjectiveValues:
        """Return the objective values of the design rows.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray | float | PenalizedObjectiveValues
            Objective columns, one row per design in input order, or a scalar for one design. A
            :class:`PenalizedObjectiveValues` record passes merit values that can hold positive
            infinity.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class PenalizedObjectiveValues(ImmutableArrayRecord):
    """Merit values of a penalized objective, marked so that positive infinity survives.

    Raw objective values must be finite. A barrier merit is positive infinity on the constraint
    boundary and in the infeasible region. This record marks values that already passed that
    validation, so nested evaluators keep the rejection. Build it only from validated raw objective
    and constraint values.

    Attributes
    ----------
    values : FloatArray
        One real value per design, in row order; positive infinity rejects the design. NaN,
        negative infinity, and complex values are invalid. Stored as a read-only copy.
    """

    values: FloatArray

    def __post_init__(self) -> None:
        """Validate ``values`` and store a read-only copy."""
        values = as_float_array(self.values, name="penalized objective")
        if values.ndim != 1 or np.any(np.isnan(values)) or np.any(np.isneginf(values)):
            raise ValueError("penalized objective must contain real scalars or positive infinity.")
        object.__setattr__(self, "values", values)
        ImmutableArrayRecord.__post_init__(self)


class ConstraintFunction(Protocol):
    """Constraint callback: design rows in, one residual group out.

    The constraint container decides whether the group holds inequalities or equalities.
    """

    def __call__(self, points: FloatArray, /) -> FloatArray | float:
        """Return the residuals of the design rows.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray | float
            Residual columns, one row per design in input order, or a scalar for one design and one
            constraint.
        """
        ...


class CombinedConstraintFunction(Protocol):
    """Constraint callback that returns the inequality and the equality group from one call.

    One call shares the model work of both groups; each group keeps its own feasibility rule.
    """

    def __call__(self, points: FloatArray, /) -> tuple[FloatArray | float, FloatArray | float]:
        """Return the inequality and the equality residuals of the design rows.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        tuple[FloatArray | float, FloatArray | float]
            Inequality and equality residual columns, one row per design in input order. An empty
            group keeps the row count with zero columns.
        """
        ...


def _constraint_matrix(value: object | None, dimension: int, name: str) -> FloatArray:
    """Return a finite coefficient matrix with one column per design variable.

    None or an empty vector gives zero rows; a vector gives one row. Linear constraints and the
    linear and quadratic program models share this rule.

    Parameters
    ----------
    value : object | None
        Real coefficient matrix with one row per constraint, one coefficient vector, an empty
        vector, or None.
    dimension : int
        Number of design variables.
    name : str
        Field name for the error messages.

    Returns
    -------
    ndarray of shape (n_rows, dimension)
        Finite coefficients.

    Raises
    ------
    ValueError
        The width differs from ``dimension`` or a coefficient is not finite.
    """

    if value is None:
        return np.empty((0, dimension), dtype=np.float64)
    matrix = as_float_array(value, name=name)
    if matrix.ndim == 1 and matrix.size == 0:
        return np.empty((0, dimension), dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise ValueError(f"{name} must have one column per design variable.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    return matrix


def _constraint_rhs(value: object | None, rows: int, name: str) -> FloatArray:
    """Return a finite right-hand-side vector with one value per coefficient row.

    Parameters
    ----------
    value : object | None
        Real right-hand-side values, or None for an absent group.
    rows : int
        Number of coefficient rows.
    name : str
        Field name for the error messages.

    Returns
    -------
    ndarray of shape (rows,)
        Finite values.

    Raises
    ------
    ValueError
        The value count differs from ``rows`` or a value is not finite.
    """

    if value is None:
        result = np.empty(0, dtype=np.float64)
    else:
        result = as_float_array(value, name=name).reshape(-1)
    if result.size != rows:
        raise ValueError(f"{name} must contain one value per constraint row.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")
    return result


def as_points(value: object, *, dimension: int | None = None, name: str = "points") -> FloatArray:
    """Return design rows as a finite two-dimensional array; a vector becomes one row.

    Parameters
    ----------
    value : object
        Design vector, or design rows with one sample per row.
    dimension : int | None
        Required number of columns; None accepts any.
    name : str
        Name for the error messages.

    Returns
    -------
    ndarray of shape (n_samples, n_variables)
        The design rows.

    Raises
    ------
    ValueError
        The input is not a vector or a matrix, has the wrong number of columns, or holds a value
        that is not finite.
    """

    points = as_float_array(value, name=name)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2:
        raise ValueError(f"{name} must be a vector or a sample-major matrix.")
    if dimension is not None and points.shape[1] != dimension:
        raise ValueError(f"{name} has dimension {points.shape[1]}, expected {dimension}.")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain only finite values.")
    return points


@dataclass(frozen=True, slots=True, eq=False)
class Bounds(ImmutableArrayRecord):
    """Closed lower and upper bounds of the design variables.

    Attributes
    ----------
    lower, upper : FloatArray
        Bounds of each variable, shape (n_variables,), with ``lower <= upper``. A lower bound can
        be ``-inf`` and an upper bound ``+inf``; equal bounds fix a variable. Stored as read-only
        copies.

    Raises
    ------
    ValueError
        The shapes differ, there is no variable, a bound is NaN, a lower bound is ``+inf`` or an
        upper bound is ``-inf``, or a lower bound exceeds its upper bound.
    """

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        """Validate the bounds; the class docstring states their domain."""
        lower = as_float_array(self.lower, name="lower").reshape(-1)
        upper = as_float_array(self.upper, name="upper").reshape(-1)
        if lower.shape != upper.shape:
            raise ValueError("lower and upper bounds must have identical shapes.")
        if lower.size == 0:
            raise ValueError("bounds must contain at least one design variable.")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("bounds must not contain NaN values.")
        if np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
            raise ValueError("lower bounds cannot be +inf and upper bounds cannot be -inf.")
        if np.any(lower > upper):
            raise ValueError("every lower bound must be less than or equal to its upper bound.")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def dimension(self) -> int:
        """Number of design variables."""

        return int(self.lower.size)

    @property
    def width(self) -> FloatArray:
        """``upper - lower`` of each variable, shape (n_variables,); infinite when unbounded."""

        return self.upper - self.lower

    def clip(self, points: ArrayLike) -> FloatArray:
        """Return the designs with each coordinate clipped to its bounds.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        ndarray of shape (n_samples, n_variables)
            New clipped array.
        """

        values = as_points(points, dimension=self.dimension)
        return np.clip(values, self.lower, self.upper)

    def contains(self, points: ArrayLike, *, tolerance: float = 0.0) -> BoolArray:
        """Return whether each design lies inside the bounds, widened by ``tolerance``.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.
        tolerance : float
            Allowance below each lower bound and above each upper bound; the stored bounds do not
            change.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            True for a row whose every coordinate lies inside the widened bounds.
        """

        values = as_points(points, dimension=self.dimension)
        tolerance = _as_real_scalar(tolerance, name="tolerance")
        return np.all(
            (values >= self.lower - tolerance) & (values <= self.upper + tolerance), axis=1
        )

    def maximum_step(self, points: ArrayLike, directions: object) -> FloatArray:
        """Return the largest step along each direction that stays inside the bounds.

        For each row, the step is the smallest bound-crossing step of the moving coordinates: upper
        bounds for positive components and lower bounds for negative ones. It is never negative, and
        an all-zero direction gives zero. The starting points must already lie inside the bounds;
        the method does not check them, so a zero step does not prove that a start lies outside.

        Parameters
        ----------
        points : array_like
            Starting designs inside the bounds, one per row.
        directions : object
            One direction per row of ``points``. One row of either input is repeated for every row
            of the other.

        Returns
        -------
        ndarray of shape (n_samples,)
            Largest step of each row, at least 0; ``inf`` when no moving coordinate meets a finite
            bound.

        Raises
        ------
        ValueError
            The two inputs have different row counts and neither has one row.
        """

        x = as_points(points, dimension=self.dimension)
        direction = as_points(directions, dimension=self.dimension, name="directions")
        if x.shape[0] != direction.shape[0]:
            if x.shape[0] == 1:
                x = np.repeat(x, direction.shape[0], axis=0)
            elif direction.shape[0] == 1:
                direction = np.repeat(direction, x.shape[0], axis=0)
            else:
                raise ValueError("points and directions must have compatible sample counts.")
        limits = np.full_like(direction, np.inf)
        positive = direction > 0.0
        negative = direction < 0.0
        limits[positive] = np.broadcast_to(self.upper, x.shape)[positive] - x[positive]
        limits[positive] /= direction[positive]
        limits[negative] = np.broadcast_to(self.lower, x.shape)[negative] - x[negative]
        limits[negative] /= direction[negative]
        result = np.min(limits, axis=1)
        result[np.all(direction == 0.0, axis=1)] = 0.0
        return np.maximum(result, 0.0)


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintValues(ImmutableArrayRecord):
    """Inequality and equality residuals of a batch of designs, with their tolerances.

    Each column keeps its own tolerance, so stacked groups from several sources keep their own
    acceptance rules.

    Attributes
    ----------
    inequality : FloatArray
        Finite inequality residuals, shape (n_samples, n_inequalities). A vector is one column.
    equality : FloatArray
        Finite equality residuals, shape (n_samples, n_equalities). A vector is one column.
    inequality_tolerance, equality_tolerance : FloatArray | float | None
        Finite tolerances, at least 0, one per column; a scalar applies to every column. None
        uses :data:`DEFAULT_CONSTRAINT_TOLERANCE` (``1e-6``) in :meth:`feasible`,
        :meth:`violation`, and :meth:`total_violation`.

    Raises
    ------
    ValueError
        A group is not a vector or a matrix, the groups have different row counts, a residual is
        not finite, or a tolerance has the wrong length or is negative or not finite.
    """

    inequality: FloatArray
    equality: FloatArray
    inequality_tolerance: FloatArray | float | None = None
    equality_tolerance: FloatArray | float | None = None

    @classmethod
    def empty(cls, sample_count: int) -> ConstraintValues:
        """Return a record with zero columns in both groups and ``sample_count`` rows.

        Parameters
        ----------
        sample_count : int
            Number of rows, at least 0.

        Returns
        -------
        ConstraintValues
            Groups of shape ``(sample_count, 0)``.
        """

        return cls(
            inequality=np.empty((sample_count, 0), dtype=np.float64),
            equality=np.empty((sample_count, 0), dtype=np.float64),
        )

    def __post_init__(self) -> None:
        """Validate the residuals, expand scalar tolerances to one per column, and freeze."""
        inequality = as_float_array(self.inequality, name="inequality")
        equality = as_float_array(self.equality, name="equality")
        if inequality.ndim == 1:
            inequality = inequality.reshape(-1, 1)
        if equality.ndim == 1:
            equality = equality.reshape(-1, 1)
        if inequality.ndim != 2 or equality.ndim != 2:
            raise ValueError("constraint residuals must be sample-major matrices.")
        if inequality.shape[0] != equality.shape[0]:
            raise ValueError("inequality and equality residuals must share a sample count.")
        if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
            raise ValueError("constraint residuals must be finite.")
        object.__setattr__(self, "inequality", inequality)
        object.__setattr__(self, "equality", equality)
        for name, residuals in (
            ("inequality_tolerance", inequality),
            ("equality_tolerance", equality),
        ):
            value = getattr(self, name)
            if value is None:
                continue
            tolerance = as_float_array(value, name=name).reshape(-1)
            if tolerance.size == 1:
                tolerance = np.full(residuals.shape[1], tolerance[0])
            if tolerance.shape != (residuals.shape[1],):
                raise ValueError(f"{name} must contain one value per constraint column.")
            if np.any(tolerance < 0.0) or not np.all(np.isfinite(tolerance)):
                raise ValueError(f"{name} must contain finite nonnegative values.")
            object.__setattr__(self, name, tolerance)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sample_count(self) -> int:
        """Number of rows (designs), shared by both groups."""

        return int(self.inequality.shape[0])

    def row(self, index: int) -> ConstraintValues:
        """Return the residuals of one row as a one-row record with the same tolerances.

        A solver uses it to keep the constraint witness of one design of a batch.

        Parameters
        ----------
        index : int
            Row, ``0 <= index < sample_count``.

        Returns
        -------
        ConstraintValues
            Groups of shapes (1, n_inequalities) and (1, n_equalities).

        Raises
        ------
        IndexError
            ``index`` lies outside ``[0, sample_count)``.
        """
        if not 0 <= index < self.sample_count:
            raise IndexError("constraint sample index is out of range.")
        return ConstraintValues(
            self.inequality[index : index + 1],
            self.equality[index : index + 1],
            self.inequality_tolerance,
            self.equality_tolerance,
        )

    def feasible(self, tolerance: float | None = None) -> BoolArray:
        """Return whether each row meets every constraint.

        Parameters
        ----------
        tolerance : float | None
            One tolerance, finite and at least 0, that replaces every column tolerance. None uses
            the column tolerances.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            True where every inequality residual and every equality magnitude is at most its
            tolerance.

        Raises
        ------
        ValueError
            ``tolerance`` is negative or not finite.
        """

        if tolerance is not None:
            tolerance = _as_real_scalar(tolerance, name="tolerance")
            if tolerance < 0.0 or not np.isfinite(tolerance):
                raise ValueError("tolerance must be finite and nonnegative.")
        inequality_limit = self.inequality_tolerance if tolerance is None else tolerance
        equality_limit = self.equality_tolerance if tolerance is None else tolerance
        if inequality_limit is None:
            inequality_limit = DEFAULT_CONSTRAINT_TOLERANCE
        if equality_limit is None:
            equality_limit = DEFAULT_CONSTRAINT_TOLERANCE
        inequality_ok = np.all(self.inequality <= inequality_limit, axis=1)
        equality_ok = np.all(np.abs(self.equality) <= equality_limit, axis=1)
        return inequality_ok & equality_ok

    def violation(self, tolerance: float | None = 0.0) -> FloatArray:
        """Return the largest constraint violation of each row.

        The violation is the largest positive inequality excess or absolute equality excess beyond
        the tolerance: the infinity norm of the excess vector, the standard reported violation of
        constrained solvers. It has the units of the residuals and does not grow with the number of
        constraints. With one shared tolerance ``t``, a row is feasible exactly when
        ``violation(0.0) <= t``. :meth:`total_violation` gives the sum instead.

        Parameters
        ----------
        tolerance : float | None
            Allowance subtracted from every excess, finite and at least 0. The default 0 gives the
            raw violation. None uses the column tolerances.

        Returns
        -------
        ndarray of shape (n_samples,)
            Largest excess of each row, at least 0; 0 for a row without constraints.

        Raises
        ------
        ValueError
            ``tolerance`` is negative or not finite.
        """

        inequality, equality = self._excesses(tolerance)
        excess = np.concatenate((inequality, equality), axis=1)
        return np.asarray(np.max(excess, axis=1, initial=0.0), dtype=np.float64)

    def total_violation(self, tolerance: float | None = 0.0) -> FloatArray:
        """Return the summed constraint violation of each row.

        The sum of the positive inequality excesses and absolute equality excesses beyond the
        tolerance is the one-norm of the excess vector. Every violated constraint adds to it, so it
        separates two infeasible designs whose largest violations are equal. Pattern search and
        Pareto search rank infeasible designs by it.

        Parameters
        ----------
        tolerance : float | None
            Allowance subtracted from every excess, finite and at least 0. The default 0 gives the
            raw violation. None uses the column tolerances.

        Returns
        -------
        ndarray of shape (n_samples,)
            Summed excess of each row, at least 0.

        Raises
        ------
        ValueError
            ``tolerance`` is negative or not finite.
        """

        inequality, equality = self._excesses(tolerance)
        return np.asarray(np.sum(inequality, axis=1) + np.sum(equality, axis=1), dtype=np.float64)

    def _excesses(self, tolerance: float | None) -> tuple[FloatArray, FloatArray]:
        """Return the inequality and absolute equality excesses beyond ``tolerance``, at least 0.

        Parameters
        ----------
        tolerance : float | None
            Allowance for every column, finite and at least 0; None uses the column tolerances.

        Returns
        -------
        inequality, equality : numpy.ndarray
            Excess matrices with the shapes of the residual groups.

        Raises
        ------
        ValueError
            ``tolerance`` is negative or not finite.
        """

        if tolerance is not None:
            tolerance = _as_real_scalar(tolerance, name="tolerance")
            if tolerance < 0.0 or not np.isfinite(tolerance):
                raise ValueError("tolerance must be finite and nonnegative.")
        inequality_limit = self.inequality_tolerance if tolerance is None else tolerance
        equality_limit = self.equality_tolerance if tolerance is None else tolerance
        if inequality_limit is None:
            inequality_limit = DEFAULT_CONSTRAINT_TOLERANCE
        if equality_limit is None:
            equality_limit = DEFAULT_CONSTRAINT_TOLERANCE
        inequality = np.maximum(self.inequality - inequality_limit, 0.0)
        equality = np.maximum(np.abs(self.equality) - equality_limit, 0.0)
        return np.asarray(inequality, dtype=np.float64), np.asarray(equality, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class LinearConstraints(ImmutableArrayRecord):
    """Linear constraints ``A @ x - b <= 0`` and ``Aeq @ x - beq == 0``.

    Attributes
    ----------
    dimension : int
        Number of design variables, at least 1.
    inequality_matrix, inequality_rhs : FloatArray | None
        Rows of A, shape (n_inequalities, dimension), and the values of b. None gives zero rows.
    equality_matrix, equality_rhs : FloatArray | None
        Rows of Aeq, shape (n_equalities, dimension), and the values of beq. None gives zero rows.
    tolerance : float
        Residual tolerance of every row, finite and at least 0.

    Raises
    ------
    TypeError
        ``dimension`` is not an integer.
    ValueError
        ``dimension`` is below 1, ``tolerance`` is negative or not finite, a matrix has the wrong
        width, a right-hand side has the wrong length, or a value is not finite.
    """

    dimension: int
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, (int, np.integer)):
            raise TypeError("dimension must be an integer.")
        if self.dimension < 1:
            raise ValueError("dimension must be a positive integer.")
        _normalize_real_fields(self)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("constraint tolerance must be finite and nonnegative.")
        inequality = _constraint_matrix(self.inequality_matrix, self.dimension, "inequality_matrix")
        equality = _constraint_matrix(self.equality_matrix, self.dimension, "equality_matrix")
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(
            self,
            "inequality_rhs",
            _constraint_rhs(self.inequality_rhs, inequality.shape[0], "inequality_rhs"),
        )
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(
            self,
            "equality_rhs",
            _constraint_rhs(self.equality_rhs, equality.shape[0], "equality_rhs"),
        )
        ImmutableArrayRecord.__post_init__(self)

    def evaluate(self, points: ArrayLike) -> ConstraintValues:
        """Return ``points @ A.T - b`` and ``points @ Aeq.T - beq`` with this tolerance.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, dimension), or one design vector.

        Returns
        -------
        ConstraintValues
            One row per design.
        """

        inequality, equality = self._residuals(as_points(points, dimension=self.dimension))
        return ConstraintValues(
            inequality=inequality,
            equality=equality,
            inequality_tolerance=self.tolerance,
            equality_tolerance=self.tolerance,
        )

    def _residuals(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the residuals of design rows that :func:`as_points` already validated.

        :class:`OptimizationProblem` calls it directly, so the rows are validated once per
        evaluation.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, dimension).

        Returns
        -------
        inequality, equality : FloatArray
            Residuals, shapes (n_samples, n_inequalities) and (n_samples, n_equalities).

        Raises
        ------
        ValueError
            A residual overflows to infinity. The check runs here, so a problem raises before its
            nonlinear callbacks run.
        """
        inequality_matrix = np.asarray(self.inequality_matrix, dtype=np.float64)
        inequality_rhs = np.asarray(self.inequality_rhs, dtype=np.float64)
        equality_matrix = np.asarray(self.equality_matrix, dtype=np.float64)
        equality_rhs = np.asarray(self.equality_rhs, dtype=np.float64)
        inequality = samples @ inequality_matrix.T - inequality_rhs
        equality = samples @ equality_matrix.T - equality_rhs
        if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
            raise ValueError("constraint residuals must be finite.")
        return inequality, equality


@dataclass(frozen=True, slots=True)
class NonlinearConstraints:
    """Nonlinear constraints: separate inequality and equality callbacks, or one combined callback.

    Attributes
    ----------
    inequality : ConstraintFunction | None
        Inequality callback; satisfied when the residual is at most the tolerance.
    equality : ConstraintFunction | None
        Equality callback; satisfied when the residual magnitude is at most the tolerance.
    combined : CombinedConstraintFunction | None
        Callback that returns both groups. It cannot be mixed with the separate callbacks,
        because the source of each group would then be unclear.
    tolerance : float
        Residual tolerance of every column, finite and at least 0.
    inequality_jacobian, equality_jacobian : callable | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Optional derivatives for the corresponding separate callbacks. Each takes one
        design vector of shape (n_variables,) and returns a finite real matrix of shape
        (n_residuals, n_variables). Row i is the gradient of nonlinear residual i.
    combined_jacobian : callable | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Derivative of ``combined``. Takes one design vector and returns both matrices
        in inequality, equality order. An absent group has shape (0, n_variables).
        :func:`~designoptpy.point.scipy_minimize` documents which methods use these derivatives.

    Raises
    ------
    TypeError
        A supplied Jacobian is not callable.
    ValueError
        ``tolerance`` is negative or not finite, ``combined`` is mixed with a separate
        callback, or a Jacobian has no matching residual callback.
    """

    inequality: ConstraintFunction | None = None
    equality: ConstraintFunction | None = None
    combined: CombinedConstraintFunction | None = None
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE
    inequality_jacobian: Callable[[FloatArray], ArrayLike] | None = None
    equality_jacobian: Callable[[FloatArray], ArrayLike] | None = None
    combined_jacobian: Callable[[FloatArray], tuple[ArrayLike, ArrayLike]] | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("constraint tolerance must be finite and nonnegative.")
        if self.combined is not None and (self.inequality is not None or self.equality is not None):
            raise ValueError("combined constraints cannot be mixed with separate callbacks.")
        for group, callback, jacobian in (
            ("inequality", self.inequality, self.inequality_jacobian),
            ("equality", self.equality, self.equality_jacobian),
            ("combined", self.combined, self.combined_jacobian),
        ):
            if jacobian is None:
                continue
            if not callable(jacobian):
                raise TypeError(f"{group}_jacobian must be callable.")
            if callback is None:
                raise ValueError(f"{group}_jacobian requires the {group} residual callback.")

    @property
    def callback_count(self) -> int:
        """Number of residual callbacks that run for each evaluated row: 0, 1, or 2.

        A combined callback counts once.
        """
        if self.combined is not None:
            return 1
        return int(self.inequality is not None) + int(self.equality is not None)

    def evaluate(self, points: ArrayLike) -> ConstraintValues:
        """Run the callbacks and return both residual groups with this tolerance.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        ConstraintValues
            One row per design; an absent group has zero columns.

        Raises
        ------
        ValueError
            A callback output is not finite or does not have one row per design.
        """

        inequality, equality = self._residuals(as_points(points))
        return ConstraintValues(
            inequality=inequality,
            equality=equality,
            inequality_tolerance=self.tolerance,
            equality_tolerance=self.tolerance,
        )

    def _residuals(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Run the callbacks once for rows that :func:`as_points` already validated.

        :class:`OptimizationProblem` calls it directly, so the rows are validated once per
        evaluation.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, n_variables).

        Returns
        -------
        inequality, equality : FloatArray
            Finite residuals with ``n_samples`` rows; zero columns for an absent group.

        Raises
        ------
        ValueError
            A callback output is not finite or does not have one row per design.
        """
        sample_count = samples.shape[0]
        if self.combined is not None:
            inequality_raw, equality_raw = self.combined(samples)
        else:
            inequality_raw = (
                np.empty((sample_count, 0), dtype=np.float64)
                if self.inequality is None
                else self.inequality(samples)
            )
            equality_raw = (
                np.empty((sample_count, 0), dtype=np.float64)
                if self.equality is None
                else self.equality(samples)
            )
        inequality = _normalize_constraint_output(
            inequality_raw, sample_count=sample_count, name="inequality"
        )
        equality = _normalize_constraint_output(
            equality_raw, sample_count=sample_count, name="equality"
        )
        return inequality, equality

    def evaluate_group(
        self, points: ArrayLike, group: Literal["inequality", "equality"]
    ) -> FloatArray:
        """Return one residual group, running only the callbacks that this group needs.

        A separate callback runs only for its own group, and an absent one gives zero columns. A
        combined callback runs once per request and this method keeps the requested group. Solvers
        that request the two groups separately, such as SciPy, then run each separate callback once
        per request instead of twice.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.
        group : {"inequality", "equality"}
            Residual group to return.

        Returns
        -------
        ndarray of shape (n_samples, n_group_constraints)
            Finite residuals of the group, one row per design.

        Raises
        ------
        ValueError
            ``group`` is another value, or the callback output does not fit the residual format.
        """

        group = parse_choice(group, ("inequality", "equality"), name="group")
        return self._group_residuals(as_points(points), group)

    def _group_residuals(
        self, samples: FloatArray, group: Literal["inequality", "equality"]
    ) -> FloatArray:
        """Return one residual group for rows that :func:`as_points` already validated.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, n_variables).
        group : {"inequality", "equality"}
            Residual group to return.

        Returns
        -------
        FloatArray
            Finite residuals of the group, shape (n_samples, n_group_constraints).

        Raises
        ------
        ValueError
            The callback output does not fit the residual format.
        """
        raw: object | None
        if self.combined is not None:
            inequality_raw, equality_raw = self.combined(samples)
            raw = inequality_raw if group == "inequality" else equality_raw
        else:
            callback = self.inequality if group == "inequality" else self.equality
            raw = None if callback is None else callback(samples)
        return _normalize_constraint_output(raw, sample_count=samples.shape[0], name=group)


def _normalize_constraint_output(
    value: object | None, *, sample_count: int, name: str
) -> FloatArray:
    """Return one callback residual group as a finite matrix with one row per design.

    None and an empty vector are an absent group (zero columns). Other values follow the shape rule
    of :func:`designoptpy.core.arrays.as_output_group`: a vector with one entry per design is one
    column, and for one design a vector is one row. A matrix keeps its width, also with zero rows.

    Parameters
    ----------
    value : object | None
        Raw residual group of a callback, or None.
    sample_count : int
        Number of design rows of the request.
    name : str
        Group name, ``"inequality"`` or ``"equality"``, for the error messages.

    Returns
    -------
    FloatArray
        Finite residuals, shape (sample_count, n_columns).

    Raises
    ------
    ValueError
        The output is not finite or cannot align with ``sample_count`` rows.
    """
    if value is None:
        return np.empty((sample_count, 0), dtype=np.float64)
    return as_output_group(value, sample_count, name=f"{name} constraint", finite=True)


def normalize_constraint_matrix(
    values: object | None, sample_count: int, *, name: str = "constraint"
) -> FloatArray:
    """Return one callback residual group as a finite matrix with one row per design.

    Use it to check a residual callback output before a solver sees it.

    Parameters
    ----------
    values : object | None
        Scalar, vector, or matrix residuals. None and ``[]`` are an absent group; a matrix keeps
        its width, also with zero rows.
    sample_count : int
        Number of designs, at least 0. A matrix must have this many rows.
    name : str
        Group name for the error messages.

    Returns
    -------
    ndarray of shape (sample_count, n_constraints)
        Finite residuals.

    Raises
    ------
    TypeError
        ``sample_count`` is not an integer.
    ValueError
        ``sample_count`` is negative, or the output has the wrong shape or a value that is not
        finite.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)):
        raise TypeError("sample_count must be a nonnegative integer.")
    if sample_count < 0:
        raise ValueError("sample_count must be a nonnegative integer.")
    return _normalize_constraint_output(values, sample_count=sample_count, name=name)


@dataclass(frozen=True, slots=True)
class EvaluationBudget:
    """Hard cap on the callback rows of one solver call.

    The cap counts objective and nonlinear constraint rows together. For a stochastic problem,
    it counts sample rows across both objective and gradient calls. Each solver
    reserves a whole batch before the call, so a batch that does not fit raises
    ``EvaluationBudgetExceededError`` and is not evaluated. Initialization, finite-difference
    probes, nested solvers, and final checks count. Work inside a callback and later plot
    evaluations do not.

    Attributes
    ----------
    total : int | None, default=None
        Largest number of rows, at least 0. Each separate inequality or equality callback counts
        its own rows; linear constraints cost no row. None means no limit.

    Raises
    ------
    ValueError
        ``total`` is negative, a boolean, or not an integer.
    """

    total: int | None = None

    def __post_init__(self) -> None:
        """Validate ``total`` and store it as a built-in ``int``."""
        value = self.total
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
        ):
            raise ValueError("evaluation_budget total must be a nonnegative integer or None.")
        if value is not None:
            # A built-in integer keeps row-cap arithmetic free of fixed-width overflow.
            object.__setattr__(self, "total", int(value))


def _integer_indices(integer_variables: IntArray | None, bounds: Bounds) -> IntArray:
    """Validate integer variables for both callback problems and coefficient models.

    Parameters
    ----------
    integer_variables : IntArray | None
        Zero-based variable indices. None means all variables are continuous.
    bounds : Bounds
        One interval per variable.

    Returns
    -------
    IntArray
        One-dimensional int64 indices in the supplied order.

    Raises
    ------
    TypeError
        The indices have more than one axis or a noninteger dtype.
    ValueError
        An index is repeated, out of range, or selects an interval without an integer.
    """
    if integer_variables is None:
        return np.empty(0, dtype=np.int64)
    raw_indices = np.asarray(integer_variables)
    if raw_indices.ndim > 1 or not np.issubdtype(raw_indices.dtype, np.integer):
        raise TypeError("integer_variables must be a one-dimensional integer array.")
    indices = raw_indices.astype(np.int64, copy=False).reshape(-1)
    if np.unique(indices).size != indices.size:
        raise ValueError("integer_variables must not contain duplicates.")
    if np.any(indices < 0) or np.any(indices >= bounds.dimension):
        raise ValueError("integer_variables contains an out-of-range zero-based index.")
    if np.any(np.ceil(bounds.lower[indices]) > np.floor(bounds.upper[indices])):
        raise ValueError("an integer variable has no integer value inside its bounds.")
    return indices


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationProblem(ImmutableArrayRecord):
    """Optimization problem: objective, starting design, bounds, constraints, and integer variables.

    The linear and the nonlinear constraints stay in two separate fields, as supplied.
    :meth:`evaluate_constraints` evaluates both, linear columns first, each column with the
    tolerance of its source. A copy made with ``dataclasses.replace`` keeps both fields.

    Attributes
    ----------
    objective : ObjectiveFunction
        Objective callback.
    initial_design : FloatArray
        Starting design or starting population, stored as rows, shape (n_starts, n_variables).
        Every row must lie inside the bounds.
    bounds : Bounds
        Bounds of each variable.
    constraints : NonlinearConstraints | None
        Nonlinear constraint callbacks; None without nonlinear constraints.
    linear_constraints : LinearConstraints | None
        Linear constraints, with one column per variable; they cost no callback row.
    integer_variables : IntArray | None
        Unique zero-based indices of the variables that must hold integer values; each needs an
        integer inside its bounds. Stored as an int64 array, empty for None.
    name : str | None
        Problem name.
    evaluation_budget : EvaluationBudget | None
        Row cap of each solver call; None without a cap.

    Raises
    ------
    TypeError
        ``evaluation_budget`` is not an ``EvaluationBudget`` or None, or ``integer_variables`` is
        not a one-dimensional integer array.
    ValueError
        A starting row lies outside the bounds or has the wrong width; the linear constraints
        have another dimension; or an integer index is repeated, out of range, or has no integer
        inside its bounds.
    """

    objective: ObjectiveFunction
    initial_design: FloatArray
    bounds: Bounds
    constraints: NonlinearConstraints | None = None
    linear_constraints: LinearConstraints | None = None
    integer_variables: IntArray | None = None
    name: str | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        initial = as_points(
            self.initial_design, dimension=self.bounds.dimension, name="initial_design"
        )
        if not np.all(self.bounds.contains(initial)):
            raise ValueError("initial_design must lie inside the supplied bounds.")
        if (
            self.linear_constraints is not None
            and self.linear_constraints.dimension != self.bounds.dimension
        ):
            raise ValueError("linear constraints and bounds have incompatible dimensions.")
        integer_indices = _integer_indices(self.integer_variables, self.bounds)
        object.__setattr__(self, "initial_design", initial)
        object.__setattr__(self, "integer_variables", integer_indices)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def has_constraints(self) -> bool:
        """Whether ``constraints`` or ``linear_constraints`` is set.

        A source can have zero residual columns.
        """

        return self.constraints is not None or self.linear_constraints is not None

    @property
    def constraint_tolerance(self) -> float:
        """Smallest tolerance of the constraint sources, or the default without a source.

        Constrained first-order checks use one scalar tolerance for their default active set and
        descent tolerance (see :class:`~designoptpy.point.StationarityOptions`). The smallest source
        tolerance keeps the rule of the strictest source. Evaluated residuals keep one tolerance per
        column; see :meth:`evaluate_constraints`.
        """

        tolerances = [
            source.tolerance
            for source in (self.linear_constraints, self.constraints)
            if source is not None
        ]
        return min(tolerances) if tolerances else DEFAULT_CONSTRAINT_TOLERANCE

    def evaluate_constraints(self, points: ArrayLike) -> ConstraintValues:
        """Evaluate every constraint source at design rows.

        In each group the linear columns come first, then the nonlinear columns; each column keeps
        the tolerance of its source. A problem without a source gives zero-column groups.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        ConstraintValues
            One row per design.

        Raises
        ------
        ValueError
            The rows are not finite or have the wrong width, a linear residual overflows, or a
            callback output does not fit the residual format.
        """

        samples = as_points(points, dimension=self.bounds.dimension)
        return self._evaluate_validated_constraints(samples)

    def _evaluate_validated_constraints(self, samples: FloatArray) -> ConstraintValues:
        """Evaluate every source at rows that :func:`as_points` already validated.

        The evaluator of :mod:`designoptpy.point.evaluation` calls it directly, so the rows are
        validated once per evaluation. It builds one record, so the stacked residuals are checked
        and copied once.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, n_variables).

        Returns
        -------
        ConstraintValues
            Residuals with per-column tolerances, in the column order of
            :meth:`evaluate_constraints`.
        """
        sources = [
            source for source in (self.linear_constraints, self.constraints) if source is not None
        ]
        if not sources:
            return ConstraintValues.empty(samples.shape[0])
        inequality_parts: list[FloatArray] = []
        equality_parts: list[FloatArray] = []
        inequality_tolerances: list[FloatArray] = []
        equality_tolerances: list[FloatArray] = []
        for source in sources:
            inequality, equality = source._residuals(samples)
            inequality_parts.append(inequality)
            equality_parts.append(equality)
            # One tolerance per column keeps the acceptance rule of each source after stacking.
            inequality_tolerances.append(np.full(inequality.shape[1], source.tolerance))
            equality_tolerances.append(np.full(equality.shape[1], source.tolerance))
        return ConstraintValues(
            np.hstack(inequality_parts),
            np.hstack(equality_parts),
            np.concatenate(inequality_tolerances),
            np.concatenate(equality_tolerances),
        )

    def evaluate_constraint_group(
        self, points: ArrayLike, group: Literal["inequality", "equality"]
    ) -> FloatArray:
        """Evaluate one residual group of every constraint source.

        The linear columns come first, then the nonlinear columns. The nonlinear source runs only
        the callbacks of the requested group, as :meth:`NonlinearConstraints.evaluate_group` states.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.
        group : {"inequality", "equality"}
            Residual group to return.

        Returns
        -------
        ndarray of shape (n_samples, n_linear_group + n_nonlinear_group)
            Finite residuals of the group, one row per design.

        Raises
        ------
        ValueError
            ``group`` is another value, or a callback output does not fit the residual format.
        """

        group = parse_choice(group, ("inequality", "equality"), name="group")
        samples = as_points(points, dimension=self.bounds.dimension)
        columns = [np.empty((samples.shape[0], 0), dtype=np.float64)]
        if self.linear_constraints is not None:
            inequality, equality = self.linear_constraints._residuals(samples)
            columns.append(inequality if group == "inequality" else equality)
        if self.constraints is not None:
            columns.append(self.constraints._group_residuals(samples, group))
        return np.hstack(columns)

    @property
    def has_integer_variables(self) -> bool:
        """Whether at least one variable must hold integer values."""

        return bool(np.asarray(self.integer_variables).size)

    def project(self, points: ArrayLike) -> FloatArray:
        """Return the designs clipped to the bounds, with the integer variables rounded.

        Rounding uses NumPy ``rint`` (an exact half goes to the even integer), and the result is
        clipped to ``[ceil(lower), floor(upper)]``, so a rounded value stays inside the bounds.

        Parameters
        ----------
        points : array_like
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        ndarray of shape (n_samples, n_variables)
            New array of projected designs.
        """

        projected = self.bounds.clip(points)
        if self.has_integer_variables:
            indices = np.asarray(self.integer_variables, dtype=np.int64)
            projected[:, indices] = np.clip(
                np.rint(projected[:, indices]),
                np.ceil(self.bounds.lower[indices]),
                np.floor(self.bounds.upper[indices]),
            )
        return projected

    def domain_contains(self, points: ArrayLike) -> BoolArray:
        """Return whether each design lies inside the bounds and meets its integer restrictions.

        The method does not project: a final check must judge the design as supplied, and projection
        can make an inadmissible design admissible. The constraints need a separate evaluation.

        Parameters
        ----------
        points : array_like
            Finite design rows, shape (n_samples, n_variables), or one design vector. An empty
            matrix keeps its width.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            True for a row inside the bounds whose integer variables hold exact integer values.
        """

        samples = as_points(points, dimension=self.bounds.dimension)
        accepted = self.bounds.contains(samples)
        if self.has_integer_variables:
            indices = np.asarray(self.integer_variables, dtype=np.int64)
            accepted &= np.all(samples[:, indices] == np.rint(samples[:, indices]), axis=1)
        return accepted

    def require_continuous(self, solver_name: str) -> None:
        """Raise ValueError when the problem has integer variables.

        A continuous-only solver calls it, because it cannot enforce integer values.

        Parameters
        ----------
        solver_name : str
            Solver name for the error message.

        Raises
        ------
        ValueError
            The problem has integer variables.
        """

        if self.has_integer_variables:
            raise ValueError(
                f"{solver_name} does not support integer_variables; use a population "
                "solver or scipy_differential_evolution."
            )

    @classmethod
    def from_bounds(
        cls,
        objective: ObjectiveFunction,
        initial_design: ArrayLike,
        lower: ArrayLike,
        upper: ArrayLike,
        *,
        constraints: NonlinearConstraints | None = None,
        linear_constraints: LinearConstraints | None = None,
        integer_variables: object | None = None,
        name: str | None = None,
        evaluation_budget: EvaluationBudget | None = None,
    ) -> OptimizationProblem:
        """Build a problem from separate lower and upper bound vectors.

        Parameters
        ----------
        objective : ObjectiveFunction
            Objective callback.
        initial_design : array_like
            Starting design, or starting population with one design per row.
        lower, upper : array_like
            Bounds of each variable.
        constraints : NonlinearConstraints | None
            Nonlinear constraint callbacks.
        linear_constraints : LinearConstraints | None
            Linear constraints.
        integer_variables : object | None
            Unique zero-based indices of the integer variables.
        name : str | None
            Problem name.
        evaluation_budget : EvaluationBudget | None
            Row cap of each solver call.

        Returns
        -------
        OptimizationProblem
            The validated problem; the class docstring states the errors.
        """

        return cls(
            objective=objective,
            initial_design=as_float_array(initial_design, name="initial_design"),
            bounds=Bounds(as_float_array(lower, name="lower"), as_float_array(upper, name="upper")),
            constraints=constraints,
            linear_constraints=linear_constraints,
            integer_variables=(
                None if integer_variables is None else np.asarray(integer_variables)
            ),
            name=name,
            evaluation_budget=evaluation_budget,
        )
