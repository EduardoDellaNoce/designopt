# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define objective callbacks, design bounds, constraint residuals, and callback work limits.

The module represents design samples as matrix rows and design variables as columns.
It uses nonpositive inequality residuals and zero equality residuals, with explicit acceptance
tolerances.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import re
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
    """Validate a real scalar before conversion; callers own the NaN and infinity rules.

    The function returns one real numeric value converted to float. This conversion to the required
    numeric type is coercion. The function validates first, so complex values cannot lose their
    imaginary component during conversion. The caller decides whether NaN or infinity is
    meaningful for its specific option.

    Parameters
    ----------
    value : object
        Real scalar, or a NumPy array or object array that holds exactly one real number.
    name : str
        Field name used in error messages.

    Returns
    -------
    float
        The real value. NaN and infinities pass through unchanged.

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
    """Decide whether a dataclass field annotation declares a scalar float control.

    The function accepts ``float`` and ``float | None`` in both forms that Python stores. A module
    with ``from __future__ import annotations`` stores the annotation as text (postponed
    evaluation); other modules store the type object. Other annotations, such as arrays, tuples,
    and callbacks, are not scalar float controls and give False.

    The function rejects another text spelling of a scalar float, such as ``Optional[float]``.
    Such a field would otherwise skip the real-value check silently, so a complex input could
    lose its imaginary part later.

    Parameters
    ----------
    annotation : object
        Field annotation, as text or as a type object.
    name : str
        Field name used in the error message.

    Returns
    -------
    bool
        True for a ``float`` or ``float | None`` field.

    Raises
    ------
    TypeError
        The text names only ``float`` and ``None``, but in an unsupported spelling.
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
    """Normalize declared float and integer controls in data records before their domain checks.

    The helper converts initialized float controls to real scalars before their individual domain
    checks. It replaces a NumPy integer in an integer control with the equal built-in ``int``.
    Array fields keep separate validators because scalar and array shape requirements differ.

    Array controls retain their owning validation. Scalar infinity and NaN
    rules also remain with the caller; this helper only validates real input
    and a single value, including NumPy and object-array scalar forms.
    Integer controls keep their owning ``validate_integer`` check. This helper changes only the
    stored integer type, so a Boolean or a float still reaches that check unchanged.

    A dataclass is a Python data record class whose declared fields define constructor arguments.
    This helper validates scalar fields without changing array-field validation.
    :func:`_is_scalar_float_annotation` decides which fields are scalar float controls. An
    integer control has the annotation ``int`` or ``int | None``.

    Parameters
    ----------
    record : object
        Dataclass instance during its ``__post_init__``. The helper replaces each scalar float
        field with its validated ``float`` value, and each NumPy integer in an integer field with
        the equal built-in ``int``.

    Returns
    -------
    None
        The helper replaces declared real scalar controls and NumPy integer controls in place. It
        leaves array fields and domain-specific validation to the caller.

    Raises
    ------
    TypeError, ValueError
        A scalar float field holds a complex, nonnumeric, or multi-value input, or uses an
        unsupported scalar annotation.

    Notes
    -----
    A NumPy integer has a fixed width. For example, ``numpy.int8`` holds values from -128 to
    127. Arithmetic such as ``max_iterations + 1`` then wraps around (integer overflow), so a
    loop limit can become negative and skip every iteration. A built-in ``int`` has no fixed
    width, so the stored count keeps its value in all later arithmetic.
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
    """Decide whether a dataclass field annotation declares a scalar integer control.

    The function accepts ``int`` and ``int | None`` as text (postponed evaluation) or as a type
    object.

    Parameters
    ----------
    annotation : object
        Field annotation, as text or as a type object.

    Returns
    -------
    bool
        True for an ``int`` or ``int | None`` field.
    """
    if not isinstance(annotation, str):
        return annotation is int or annotation == (int | None)
    return annotation.replace(" ", "") in _SCALAR_INTEGER_ANNOTATIONS


class ObjectiveFunction(Protocol):
    """A scalar or vectorized objective function with one sample per row.

    The function accepts design samples in rows and returns scalar or per-row objective values.
    The consuming evaluator determines whether objective columns need scalarization.

    Vectorized evaluation accepts several design rows in one call, instead of requiring one call
    per design. This batch computation is vectorization. The evaluator invokes the supplied
    function or object through function-call syntax. This callable serves as its evaluation
    callback.
    """

    def __call__(self, points: FloatArray, /) -> FloatArray | float | PenalizedObjectiveValues:
        """Return objective values for the supplied design rows.

        Output rows stay aligned with input designs, so each merit uses the correct model values.
        The evaluator reduces multiple objective columns to one scalar when required.

        Parameters
        ----------
        points : FloatArray
            Design matrix with shape (n_samples, n_variables).

        Returns
        -------
        FloatArray | float | PenalizedObjectiveValues
            Objective columns per design, or a scalar for one design.
            Explicitly marked transformed values can preserve positive-infinity barrier rejection.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class PenalizedObjectiveValues(ImmutableArrayRecord):
    """Mark scalar solver values after validated penalty evaluation.

    The record stores one real scalar per design, including positive infinity for barrier
    rejection. Raw objective callbacks still require finite values.
    Construct this result only after the raw objective and constraint values pass validation.
    The explicit type preserves rejection across nested objective evaluators.
    A barrier excludes its boundary and infeasible region from the finite objective domain.

    Attributes
    ----------
    values : FloatArray
        One-dimensional scalar values in design-row order.
        NaN, negative infinity, and complex values are invalid.
    """

    values: FloatArray

    def __post_init__(self) -> None:
        """Validate scalar rejection scores and retain independent read-only storage.

        The method rejects undefined arithmetic and preserves positive infinity as a
        barrier-domain marker. Independent storage prevents callback buffers from changing accepted
        evaluation evidence.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`PenalizedObjectiveValues`.

        Returns
        -------
        None
            The method validates and initializes this PenalizedObjectiveValues instance in place.
            It returns no value.
        """
        values = as_float_array(self.values, name="penalized objective")
        if values.ndim != 1 or np.any(np.isnan(values)) or np.any(np.isneginf(values)):
            raise ValueError("penalized objective must contain real scalars or positive infinity.")
        object.__setattr__(self, "values", values)
        ImmutableArrayRecord.__post_init__(self)


class ConstraintFunction(Protocol):
    """A scalar or vectorized constraint function.

    The function accepts design samples in rows and returns one residual output group. The
    consuming constraint container determines whether that output group represents inequalities
    or equalities.

    A residual output group contains related values, such as all inequality residuals. Processing
    several design rows in one call is vectorization. The constraint container invokes the
    supplied function or object through function-call syntax. This callable serves as its
    evaluation callback.
    """

    def __call__(self, points: FloatArray, /) -> FloatArray | float:
        """Return one constraint residual group for the supplied design rows.

        Output rows stay aligned with designs. The consuming container applies inequality or
        equality feasibility rules to this group.

        Parameters
        ----------
        points : FloatArray
            Design matrix with shape (n_samples, n_variables).

        Returns
        -------
        FloatArray | float
            Residual columns per design, or a scalar for one design and one constraint.
        """
        ...


class CombinedConstraintFunction(Protocol):
    """A callback returning inequality and equality residuals.

    The callback returns separate inequality and equality groups for the same design rows.
    One combined call shares model work while preserving both feasibility conventions. The
    evaluator invokes this supplied function or callable object as a callback. A callable supports
    function-call syntax.
    """

    def __call__(self, points: FloatArray, /) -> tuple[FloatArray | float, FloatArray | float]:
        """Return inequality and equality residual groups from one model evaluation.

        The callback shares work for both groups while preserving their separate feasibility
        rules. Inequalities require nonpositive residuals; equalities require zero within their
        tolerances.

        Parameters
        ----------
        points : FloatArray
            Design matrix with shape (n_samples, n_variables).

        Returns
        -------
        tuple[FloatArray | float, FloatArray | float]
            Inequality and equality residual columns in the supplied design-row order.
            Empty groups retain the sample count with zero columns.
        """
        ...


def _constraint_matrix(value: object | None, dimension: int, name: str) -> FloatArray:
    """Normalize one optional coefficient matrix.

    The function returns finite coefficient rows with one column per design variable.
    None or an empty vector becomes an empty group with the declared design width.
    A vector becomes one row. Linear constraints and the linear and quadratic program models
    share this rule.

    Parameters
    ----------
    value : object | None
        Real coefficient matrix with one row per constraint, one coefficient vector, an empty
        vector, or None.
    dimension : int
        Required number of columns, one per design variable.
    name : str
        Field name used in error messages.

    Returns
    -------
    ndarray of shape (n_rows, dimension)
        Finite real coefficients; zero rows for an absent group.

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
    """Normalize one optional constraint right-hand side.

    The function returns a finite flattened vector with one value per coefficient row.
    Matching widths keep each residual paired with its own right-hand side.

    Parameters
    ----------
    value : object | None
        Real right-hand-side values, or None for an absent group.
    rows : int
        Required number of values, one per coefficient row.
    name : str
        Field name used in error messages.

    Returns
    -------
    ndarray of shape (rows,)
        Finite real right-hand-side values.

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
    """Return a two-dimensional point array with one sample per row.

    The function returns finite real design samples as a two-dimensional matrix.
    It converts a vector to one design row, so downstream callbacks use consistent sample
    orientation. This row has a singleton sample dimension, meaning the sample axis has length
    one.

    Parameters
    ----------
    value : object
        Numeric design vector or design matrix with one sample per row.
    dimension : int | None
        Required number of design columns when supplied.
    name : str
        Name used in validation error messages or plot labels.

    Returns
    -------
    ndarray of shape (n_samples, n_dimensions)
        Points with one sample per row; a one-dimensional input becomes a single row.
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
    """Closed lower and upper bounds for a design vector.

    The record stores ordered closed intervals for each design coordinate and allows outward
    infinite limits. NaN and inward infinite limits cannot describe valid coordinate intervals.

    Attributes
    ----------
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    """

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        """Validate ordered real bound vectors and retain independent read-only arrays.

        The method requires matching dimensions and allows infinity only at outward endpoints.
        Fixed intervals remain valid because projection can keep a coordinate constant.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`Bounds`.

        Returns
        -------
        None
            The method validates and initializes this Bounds instance in place. It returns no
            value.
        """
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
        """Number of design variables.

        The property returns the common number of lower and upper bound entries.
        Each entry defines one design coordinate.

        The property has no explicit inputs. It reads ``lower`` from this Bounds instance.

        Returns
        -------
        int
            Number of entries in the lower and upper bound vectors.
        """

        return int(self.lower.size)

    @property
    def width(self) -> FloatArray:
        """Per-variable design-space widths.

        The property subtracts each lower limit from its corresponding upper limit.
        Unbounded coordinate intervals can therefore have infinite width.

        The property has no explicit inputs. It reads ``lower`` and ``upper`` from this Bounds
        instance.

        Returns
        -------
        ndarray of shape (n_dimensions,)
            Elementwise ``upper - lower`` widths, which may be infinite.
        """

        return self.upper - self.lower

    def clip(self, points: ArrayLike) -> FloatArray:
        """Clip one or more points to the bounds.

        The method returns design rows after replacing values below or above their coordinate
        limits. Elementwise clipping projects each coordinate independently onto its closed
        interval.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions)
            Points clipped elementwise to the closed bounds.
        """

        values = as_points(points, dimension=self.dimension)
        return np.clip(values, self.lower, self.upper)

    def contains(self, points: ArrayLike, *, tolerance: float = 0.0) -> BoolArray:
        """Return one containment flag per supplied point.

        The method checks every coordinate in each design row against lower and upper limits
        expanded by tolerance. A row belongs to the box only when all coordinate comparisons pass.

        Slack here is the extra tolerance outside a bound, rather than a change to the stored
        bound itself. NumPy pairs each per-coordinate bound vector with every design row by
        broadcasting. An omitted leading sample axis acts as a singleton dimension, whose length
        is one.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.
        tolerance : float
            Additive slack applied below each lower bound and above each upper bound.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            True for rows lying within the bounds expanded by ``tolerance``.
        """

        values = as_points(points, dimension=self.dimension)
        tolerance = _as_real_scalar(tolerance, name="tolerance")
        return np.all(
            (values >= self.lower - tolerance) & (values <= self.upper + tolerance), axis=1
        )

    def maximum_step(self, points: ArrayLike, directions: object) -> FloatArray:
        """Largest nonnegative step along each direction that remains bounded.

        The method returns the smallest bound-crossing step among moving coordinates in each row.
        Positive directions use upper bounds and negative directions use lower bounds. An all-zero
        direction gives zero, and the step is never negative. Starting points must already satisfy
        the bounds. This calculation does not check or repair them. A zero result therefore does not
        certify an out-of-bounds starting point.

        If either input has one row, the method reuses it across the other input rows. Its
        length-one sample axis is a singleton dimension. This repetition implements row
        broadcasting.

        Parameters
        ----------
        points : object
            In-bounds starting points, with one sample per row.
        directions : object
            One direction per point, or one row broadcast to every point.

        Returns
        -------
        ndarray of shape (n_samples,)
            Largest admissible nonnegative step for each in-bounds starting row.
            An all-zero direction uses the zero-step convention.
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
    """Inequality and equality residuals with one sample per row.

    The record stores finite inequality and equality matrices with matching sample counts and
    optional per-column tolerances. Keeping source tolerances prevents combined residual groups
    from weakening the acceptance rules of another group.

    One supplied tolerance value applies to every residual column. Reusing the scalar across
    columns is broadcasting.

    Attributes
    ----------
    inequality : FloatArray
        Evaluated inequality residuals, shape (n_samples, n_inequalities).
        Nonpositive values satisfy the inequality before any tolerance allowance.
    equality : FloatArray
        Evaluated equality residuals, shape (n_samples, n_equalities).
        Zero values satisfy the equality before any tolerance allowance.
    inequality_tolerance, equality_tolerance : FloatArray | float | None
        Optional finite nonnegative acceptance limits, one per residual column.
        A scalar broadcasts. Omitted limits use ``DEFAULT_CONSTRAINT_TOLERANCE`` (``1e-6``)
        in :meth:`feasible`.
    """

    inequality: FloatArray
    equality: FloatArray
    inequality_tolerance: FloatArray | float | None = None
    equality_tolerance: FloatArray | float | None = None

    @classmethod
    def empty(cls, sample_count: int) -> ConstraintValues:
        """Construct empty constraint values for a sample batch.

        The method returns zero-column inequality and equality matrices for the requested number
        of samples. These empty groups represent absent constraints without losing sample
        alignment.

        Parameters
        ----------
        sample_count : int
            Nonnegative number of sample rows in both empty matrices.

        Returns
        -------
        ConstraintValues
            Residual container with inequality and equality shapes
            ``(sample_count, 0)``.
        """

        return cls(
            inequality=np.empty((sample_count, 0), dtype=np.float64),
            equality=np.empty((sample_count, 0), dtype=np.float64),
        )

    def __post_init__(self) -> None:
        """Normalize finite residual rows and optional per-column acceptance limits.

        The method requires both residual families to share the same sample count.
        It broadcasts scalar tolerances to columns, so combined sources keep their own acceptance
        rules.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`ConstraintValues`.

        Returns
        -------
        None
            The method validates and initializes this ConstraintValues instance in place. It
            returns no value.
        """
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
        """Number of evaluated samples.

        The property returns the shared number of inequality and equality rows.
        Construction requires both groups to describe the same design samples.

        The property has no explicit inputs. It reads ``inequality`` from this ConstraintValues
        instance.

        Returns
        -------
        int
            Shared row count of the inequality and equality matrices.
        """

        return int(self.inequality.shape[0])

    def row(self, index: int) -> ConstraintValues:
        """Return the residuals of one sample as a one-row record with the same tolerances.

        A solver uses this to keep the constraint values of one accepted design (its constraint
        witness) out of a batch observation.

        Parameters
        ----------
        index : int
            Sample row in ``[0, sample_count)``.

        Returns
        -------
        ConstraintValues
            Inequality and equality rows of that sample, shapes (1, n_inequalities) and
            (1, n_equalities), with this record's per-column tolerances.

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
        """Return feasibility flags under the standard residual convention.

        The method returns true for rows whose inequalities and equality magnitudes meet their
        acceptance limits. An explicit tolerance replaces the source tolerances. Otherwise each
        source tolerance applies, with ``DEFAULT_CONSTRAINT_TOLERANCE`` as its default.

        Parameters
        ----------
        tolerance : float | None
            Maximum inequality residual and maximum absolute equality residual
            accepted as feasible. An explicit value overrides source tolerances.
            Omitted, use each column's source tolerance, or ``DEFAULT_CONSTRAINT_TOLERANCE``
            (``1e-6``) when absent.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            True where every inequality is at most ``tolerance`` and every
            equality magnitude is at most ``tolerance``.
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
        """Return the largest constraint violation of each sample.

        The method gives, per row, the largest positive inequality excess or absolute equality
        excess after the requested allowance. Rows whose constraints are all satisfied, and rows
        without constraints, give zero. This is the reported constraint violation.

        Parameters
        ----------
        tolerance : float | None
            Residual allowance subtracted before the positive inequality and
            absolute-equality excesses are compared. Default zero retains the
            raw largest violation. None uses each column's source tolerance,
            falling back to ``DEFAULT_CONSTRAINT_TOLERANCE`` (``1e-6``) when source evidence
            is absent.

        Returns
        -------
        ndarray of shape (n_samples,)
            Largest inequality excess or absolute equality excess beyond tolerance.

        Notes
        -----
        The largest excess is the infinity norm of the excess vector. It is the standard
        reported constraint violation of constrained optimization solvers. It has the
        units of the feasibility tolerance: for one shared tolerance ``t``, a row is feasible
        exactly when ``violation(0.0) <= t``. It does not grow with the number of constraints.
        :meth:`total_violation` returns the summed overall violation that the pattern-search
        and Pareto-search ranking rules use.
        """

        inequality, equality = self._excesses(tolerance)
        excess = np.concatenate((inequality, equality), axis=1)
        return np.asarray(np.max(excess, axis=1, initial=0.0), dtype=np.float64)

    def total_violation(self, tolerance: float | None = 0.0) -> FloatArray:
        """Return the summed overall constraint violation of each sample.

        The method sums positive inequality excesses and absolute equality excesses after
        applying the requested allowance. Satisfied residuals contribute zero, so the result
        measures violation without negative cancellation.

        Parameters
        ----------
        tolerance : float | None
            Residual allowance subtracted before positive inequality and
            absolute-equality excesses are accumulated. Default zero retains
            raw overall violation. None uses each column's source tolerance,
            falling back to ``DEFAULT_CONSTRAINT_TOLERANCE`` (``1e-6``) when source evidence
            is absent.

        Returns
        -------
        ndarray of shape (n_samples,)
            Sum of inequality excess and absolute equality excess beyond tolerance.

        Notes
        -----
        The sum is the one-norm of the excess vector. Every violated constraint adds to it, so
        it separates two infeasible designs whose largest violations are equal. Pattern search
        and Pareto search rank infeasible designs by this overall violation. The method
        :meth:`violation` reports the largest violation.
        """

        inequality, equality = self._excesses(tolerance)
        return np.asarray(np.sum(inequality, axis=1) + np.sum(equality, axis=1), dtype=np.float64)

    def _excesses(self, tolerance: float | None) -> tuple[FloatArray, FloatArray]:
        """Return the nonnegative inequality and absolute equality excesses beyond an allowance.

        Parameters
        ----------
        tolerance : float | None
            Finite nonnegative allowance for every column. None uses each column's source
            tolerance, or ``DEFAULT_CONSTRAINT_TOLERANCE`` (``1e-6``) when it is absent.

        Returns
        -------
        inequality, equality : numpy.ndarray
            Excess matrices with the shapes of the residual groups. Satisfied entries are zero.

        Raises
        ------
        ValueError
            If ``tolerance`` is negative or not finite.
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
    """Linear residuals ``A @ x - b <= 0`` and ``Aeq @ x - beq == 0``.

    The record stores affine (linear terms plus a constant) coefficients and one finite
    nonnegative tolerance. It evaluates inequalities and equalities separately because their
    residual acceptance rules differ.

    Attributes
    ----------
    dimension : int
        Number of design coordinates shared by both coefficient matrices. A positive integer.
    inequality_matrix : FloatArray | None
        Coefficient rows A for A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand side values b, one per inequality row.
    equality_matrix : FloatArray | None
        Coefficient rows Aeq for Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand side values beq, one per equality row.
    tolerance : float
        Finite nonnegative residual acceptance tolerance.
    """

    dimension: int
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE

    def __post_init__(self) -> None:
        """Validate affine constraint dimensions, right-hand sides, and residual tolerance.

        The method normalizes absent families to zero-row matrices and requires finite matching
        coefficient data. One coefficient row defines one residual column when design rows are
        evaluated.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LinearConstraints`.

        Returns
        -------
        None
            The method validates and initializes this LinearConstraints instance in place. It
            returns no value.
        """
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
        """Evaluate both linear residual families for a batch with one sample per row.

        The method returns ``points @ A.T - b`` and ``points @ Aeq.T - beq`` with the source
        tolerance attached. Matrix multiplication evaluates all design rows without invoking a
        user callback.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.

        Returns
        -------
        ConstraintValues
            Inequality matrix ``points @ A.T - b`` and equality matrix
            ``points @ Aeq.T - beq``, retaining one row per point.
        """

        inequality, equality = self._residuals(as_points(points, dimension=self.dimension))
        return ConstraintValues(
            inequality=inequality,
            equality=equality,
            inequality_tolerance=self.tolerance,
            equality_tolerance=self.tolerance,
        )

    def _residuals(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``samples @ A.T - b`` and ``samples @ Aeq.T - beq`` for validated design rows.

        The public :meth:`evaluate` validates the rows and then calls this function.
        :class:`OptimizationProblem` calls it directly after its own validation, so the rows are
        checked once per evaluation.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, dimension), already validated by
            :func:`as_points`.

        Returns
        -------
        inequality, equality : FloatArray
            Residual matrices, shapes (n_samples, n_inequality_rows) and
            (n_samples, n_equality_rows); zero columns for an absent family.

        Raises
        ------
        ValueError
            A residual overflows to an infinite value. The check runs here, so a problem with
            nonlinear constraints raises before their callbacks run.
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
    """Explicit callbacks for nonlinear inequality and equality residuals.

    The record stores separate residual callbacks or one combined callback, with a finite
    nonnegative tolerance. It rejects mixed combined and separate callback definitions to avoid
    ambiguous output sources.
    :meth:`evaluate` returns both groups. :meth:`evaluate_group` returns one group and runs a
    separate callback only for its own group.

    Attributes
    ----------
    inequality : ConstraintFunction | None
        Optional inequality callback; nonpositive residuals are feasible.
    equality : ConstraintFunction | None
        Optional equality callback; zero residuals are feasible.
    combined : CombinedConstraintFunction | None
        Optional callback returning both inequality and equality residual groups.
    tolerance : float
        Finite nonnegative residual acceptance tolerance.
    """

    inequality: ConstraintFunction | None = None
    equality: ConstraintFunction | None = None
    combined: CombinedConstraintFunction | None = None
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE

    def __post_init__(self) -> None:
        """Validate the acceptance tolerance and reject ambiguous callback sources.

        The method requires a finite nonnegative tolerance and either separate or combined
        callback definitions. Mixing both definitions would leave the residual source unclear.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`NonlinearConstraints`.

        Returns
        -------
        None
            The method validates and initializes this NonlinearConstraints instance in place. It
            returns no value.
        """
        _normalize_real_fields(self)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("constraint tolerance must be finite and nonnegative.")
        if self.combined is not None and (self.inequality is not None or self.equality is not None):
            raise ValueError("combined constraints cannot be mixed with separate callbacks.")

    @property
    def callback_count(self) -> int:
        """Number of independent user callbacks invoked for each evaluated row.

        The property counts user callback sources, with a combined nonlinear callback counting
        once.

        The property has no explicit inputs. It reads ``combined``, ``equality``, and
        ``inequality`` from this NonlinearConstraints instance.

        Returns
        -------
        int
            Nonlinear callbacks per evaluated row: 0, 1, or 2.
        """
        if self.combined is not None:
            return 1
        return int(self.inequality is not None) + int(self.equality is not None)

    def evaluate(self, points: ArrayLike) -> ConstraintValues:
        """Evaluate constraints and normalize their layout with one sample per row.

        The method invokes the configured residual callbacks and normalizes both outputs to
        finite design-row matrices. It attaches the source acceptance tolerance, so later
        feasibility checks preserve the callback rules.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.

        Returns
        -------
        ConstraintValues
            Normalized finite inequality and equality matrices with one row per point.
        """

        inequality, equality = self._residuals(as_points(points))
        return ConstraintValues(
            inequality=inequality,
            equality=equality,
            inequality_tolerance=self.tolerance,
            equality_tolerance=self.tolerance,
        )

    def _residuals(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Run the callbacks once for validated design rows and normalize both residual groups.

        The public :meth:`evaluate` validates the rows and then calls this function.
        :class:`OptimizationProblem` calls it directly after its own validation, so the rows are
        checked once per evaluation. The callbacks still receive the same rows.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, n_variables), already validated by
            :func:`as_points`.

        Returns
        -------
        inequality, equality : FloatArray
            Finite residual matrices with ``n_samples`` rows; zero columns for an absent group.

        Raises
        ------
        ValueError
            A callback output is not finite or cannot align with the design rows.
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
        """Evaluate one residual group and run only the callbacks that this group needs.

        A separate ``inequality`` or ``equality`` callback runs only for its own group, and an
        absent callback gives a zero-column matrix. A ``combined`` callback returns both groups
        in one call, so it runs once for each group request and this method keeps the requested
        group.

        Some solvers request the two groups in separate calls, for example SciPy, which takes one
        constraint object per group. Evaluating only the requested group then runs each separate
        callback once per request instead of twice.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.
        group : {"inequality", "equality"}
            Residual group to return.

        Returns
        -------
        ndarray of shape (n_samples, n_group_constraints)
            Finite residuals of the requested group, with one row per point. Nonpositive
            inequality residuals and zero equality residuals satisfy their constraints before any
            tolerance allowance.

        Raises
        ------
        ValueError
            ``group`` is not ``"inequality"`` or ``"equality"``, or the callback output violates
            the residual format.
        """

        group = parse_choice(group, ("inequality", "equality"), name="group")
        return self._group_residuals(as_points(points), group)

    def _group_residuals(
        self, samples: FloatArray, group: Literal["inequality", "equality"]
    ) -> FloatArray:
        """Run only the callbacks of one group for validated design rows and normalize them.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, n_variables), already validated by
            :func:`as_points`.
        group : {"inequality", "equality"}
            Residual group to return.

        Returns
        -------
        FloatArray
            Finite residuals of the group, shape (n_samples, n_group_constraints).

        Raises
        ------
        ValueError
            The callback output violates the residual format.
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
    """Normalize finite real residuals, retaining known width for empty batches.

    The function returns a finite real residual matrix with one row per requested sample.
    ``None`` denotes an absent output group. Other values follow the output-group shape rule
    of :func:`designoptpy.core.arrays.as_output_group`. The empty vector is also an absent group.
    A vector with one entry per sample is one column. For one sample, a vector is one row.
    Supplied matrices keep their declared width, also for an empty batch.

    Parameters
    ----------
    value : object | None
        Raw residual output group of a callback, or None for an absent group.
    sample_count : int
        Number of design rows in the request.
    name : str
        Group name, ``"inequality"`` or ``"equality"``, used in error messages.

    Returns
    -------
    FloatArray
        Finite real residuals, shape (sample_count, n_columns); zero columns for an absent group.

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
    """Normalize a callback residual output group to a finite matrix with one sample per row.

    The function validates the sample count and normalizes one residual group to design rows.
    Sample alignment prevents residuals from being assigned to the wrong design.

    Parameters
    ----------
    values : object | None
        Scalar, vector, or matrix residual output. ``None`` and ``[]`` are absent
        callbacks; a matrix keeps its declared width even when there are no rows.
    sample_count : int
        Number of requested samples. Supplied matrices must have this row count.
    name : str
        Output-group name used in error messages.

    Returns
    -------
    ndarray of shape (sample_count, n_constraints)
        Finite real residuals with validated orientation.

    Raises
    ------
    ValueError
        Output dimension count, row count, or real finite values violate the required format.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)):
        raise TypeError("sample_count must be a nonnegative integer.")
    if sample_count < 0:
        raise ValueError("sample_count must be a nonnegative integer.")
    return _normalize_constraint_output(values, sample_count=sample_count, name=name)


@dataclass(frozen=True, slots=True)
class EvaluationBudget:
    """Optional hard limit on the total callback rows of one accounted invocation.

    The budget sets one optional hard cap on the design rows sent to the objective and the
    constraint callbacks together. It reserves whole batches before model evaluation, so a
    rejected batch does not partially consume its request.

    The budget measures design rows passed to callbacks, rather than elapsed time or retained
    history size. One shared cap applies: every objective and constraint recorder of a solver
    reserves rows from one ``EvaluationBudget``.

    Parameters
    ----------
    total : int | None
        Maximum design rows sent to the objective callback and to the nonlinear constraint
        callbacks together, or unlimited when None. Each separate inequality or equality
        callback counts its own rows. Linear arithmetic is excluded.

    Notes
    -----
    Whole callback batches are reserved before invocation. A batch that does
    not fit raises ``EvaluationBudgetExceededError`` without partial evaluation.
    Callback-accounted solvers include initialization, probes, nested work,
    and final checks. Work performed inside the supplied function and later plot evaluations
    are outside this boundary. The default preserves unlimited work.
    """

    total: int | None = None

    def __post_init__(self) -> None:
        """Require an optional nonnegative integer row cap.

        The method accepts a nonnegative integer limit or None and rejects a boolean limit.
        A discrete row cap measures work rather than a truth-valued option.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`EvaluationBudget`.

        Returns
        -------
        None
            The method validates and initializes this EvaluationBudget instance in place. It
            returns no value.
        """
        value = self.total
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
        ):
            raise ValueError("evaluation_budget total must be a nonnegative integer or None.")
        if value is not None:
            # A built-in integer keeps row-cap arithmetic free of fixed-width overflow.
            object.__setattr__(self, "total", int(value))


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationProblem(ImmutableArrayRecord):
    """A bounded callable optimization problem.

    The record stores a validated starting design, objective, bounds, constraints, and integer
    coordinate metadata. It keeps the linear and the nonlinear constraint sources in two separate
    fields, exactly as supplied. :meth:`evaluate_constraints` evaluates both sources together:
    the linear residual columns first, then the nonlinear columns, each column with the tolerance
    of its source. Thus a looser source cannot weaken the acceptance rule of a stricter one.

    Attributes
    ----------
    objective : ObjectiveFunction
        Callback receiving design rows and returning one or more objective columns.
        Evaluated values belong to result records, not this problem definition.
    initial_design : FloatArray
        Initial point or starting population with one design per row.
    bounds : Bounds
        Closed lower and upper limits for each design coordinate.
    constraints : NonlinearConstraints | None
        Optional provider of nonlinear inequality and equality residuals for design rows.
        It holds only the nonlinear callbacks; the linear rows stay in ``linear_constraints``.
    linear_constraints : LinearConstraints | None
        Optional affine (linear terms plus a constant) residual coefficients. Coefficient
        arithmetic evaluates them, so they add no callback rows.
    integer_variables : IntArray | None
        Unique zero-based (first index is 0) coordinate indices that require integer values.
    name : str | None
        Optional descriptive problem name.
    evaluation_budget : EvaluationBudget | None
        Optional hard cap on callback rows for the complete accounted invocation.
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
        """Validate starting designs, constraint dimensions, and integer-coordinate metadata.

        The method requires starts inside bounds and an admissible integer for each declared
        integer index. It requires linear coefficients with one column per design variable. It
        keeps both constraint sources unchanged, so a copy made with ``dataclasses.replace``
        keeps them too.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`OptimizationProblem`.

        Returns
        -------
        None
            The method validates and initializes this OptimizationProblem instance in place. It
            returns no value.
        """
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
        integer_variables = self.integer_variables
        if integer_variables is None:
            integer_indices = np.empty(0, dtype=np.int64)
        else:
            raw_indices = np.asarray(integer_variables)
            if raw_indices.ndim > 1 or not np.issubdtype(raw_indices.dtype, np.integer):
                raise TypeError("integer_variables must be a one-dimensional integer array.")
            integer_indices = raw_indices.astype(np.int64, copy=False).reshape(-1)
            if np.unique(integer_indices).size != integer_indices.size:
                raise ValueError("integer_variables must not contain duplicates.")
            if np.any(integer_indices < 0) or np.any(integer_indices >= self.bounds.dimension):
                raise ValueError("integer_variables contains an out-of-range zero-based index.")
            if np.any(
                np.ceil(self.bounds.lower[integer_indices])
                > np.floor(self.bounds.upper[integer_indices])
            ):
                raise ValueError("an integer variable has no integer value inside its bounds.")
        object.__setattr__(self, "initial_design", initial)
        object.__setattr__(self, "integer_variables", integer_indices)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def has_constraints(self) -> bool:
        """Whether the problem has a linear or a nonlinear constraint source.

        The property has no explicit inputs. It reads ``constraints`` and ``linear_constraints``
        from this OptimizationProblem instance.

        Returns
        -------
        bool
            True when ``constraints`` or ``linear_constraints`` is set. A source can still have
            zero residual columns.
        """

        return self.constraints is not None or self.linear_constraints is not None

    @property
    def constraint_tolerance(self) -> float:
        """Smallest residual acceptance tolerance of the configured constraint sources.

        Constrained first-order checks use one scalar tolerance for their default active set and
        their default descent tolerance ``max(sqrt(tolerance), 1e-6)``. The smallest source
        tolerance keeps the rule of the strictest source, so a looser source cannot weaken the
        certificate of a stricter one. Evaluated residuals keep
        one tolerance per column; see :meth:`evaluate_constraints`.

        The property has no explicit inputs. It reads ``constraints`` and ``linear_constraints``
        from this OptimizationProblem instance.

        Returns
        -------
        float
            Finite nonnegative tolerance: the minimum over the linear and the nonlinear source,
            or ``DEFAULT_CONSTRAINT_TOLERANCE`` when the problem has no constraint source.
        """

        tolerances = [
            source.tolerance
            for source in (self.linear_constraints, self.constraints)
            if source is not None
        ]
        return min(tolerances) if tolerances else DEFAULT_CONSTRAINT_TOLERANCE

    def evaluate_constraints(self, points: ArrayLike) -> ConstraintValues:
        """Evaluate every constraint source at design rows with per-column tolerances.

        The method evaluates the linear rows with coefficient arithmetic and runs the nonlinear
        callbacks. In each group, the linear residual columns come first and the nonlinear columns
        follow. Each column keeps the tolerance of its own source. A problem without constraint
        sources gives zero-column groups.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.

        Returns
        -------
        ConstraintValues
            Inequality residuals (feasible when at most the tolerance) and equality residuals
            (feasible when their magnitude is at most the tolerance), one row per point.
        """

        samples = as_points(points, dimension=self.bounds.dimension)
        return self._evaluate_validated_constraints(samples)

    def _evaluate_validated_constraints(self, samples: FloatArray) -> ConstraintValues:
        """Evaluate every constraint source at validated design rows and build one record.

        :meth:`evaluate_constraints` validates the rows and then calls this function. The
        evaluator of :mod:`designoptpy.point.evaluation` calls it directly after its own
        validation, so the rows are checked once per evaluation. The function stacks the residual
        columns of the sources, linear first, and gives each column the tolerance of its source.
        It builds one record, so the stacked residuals are checked and copied once.

        Parameters
        ----------
        samples : FloatArray
            Finite design rows, shape (n_samples, n_variables), already validated by
            :func:`as_points` with the problem dimension.

        Returns
        -------
        ConstraintValues
            Residuals of all sources with per-column tolerances, one row per design; zero-column
            groups without a constraint source.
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

        The method returns the linear residual columns of the group first, then the nonlinear
        columns. The nonlinear source runs only the callbacks of the requested group, as
        :meth:`NonlinearConstraints.evaluate_group` states. Solvers that request the two groups
        separately, such as SciPy, then run each separate callback once per request.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.
        group : {"inequality", "equality"}
            Residual group to return.

        Returns
        -------
        ndarray of shape (n_samples, n_linear_group + n_nonlinear_group)
            Finite residuals of the group, one row per point.

        Raises
        ------
        ValueError
            ``group`` is not ``"inequality"`` or ``"equality"``, or a callback output violates
            the residual format.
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
        """Whether any variable is constrained to integer values.

        The property returns whether the problem declares any integer coordinate indices.
        An empty index array describes a continuous problem.

        The property has no explicit inputs. It reads ``integer_variables`` from this
        OptimizationProblem instance.

        Returns
        -------
        bool
            True when at least one zero-based integer-variable index is declared.
        """

        return bool(np.asarray(self.integer_variables).size)

    def project(self, points: ArrayLike) -> FloatArray:
        """Clip points to the bounds and round declared integer variables.

        The method clips design rows and rounds declared integer coordinates to the nearest
        admissible integer. NumPy ``rint`` rounds an exact half to the even integer. The final
        integer interval uses ceil(lower) and floor(upper), so rounded coordinates remain inside
        bounds.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions)
            Bounded designs with declared integer columns rounded and re-clipped.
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
        """Check box bounds and declared integer restrictions without repairing designs.

        The method returns one boolean per design row. A row is accepted only when every
        coordinate lies inside its original bounds and every declared integer coordinate is an
        integer.
        Nonlinear and linear residual constraints require separate evaluation.

        Projection can make an inadmissible proposal admissible. Qualification must inspect the
        supplied proposal instead. Integer checks use represented integer values because
        :meth:`project` returns rounded coordinates exactly.

        Parameters
        ----------
        points : object
            Finite real design samples with one row per sample and one column per variable.
            An empty matrix retains the declared design width.

        Returns
        -------
        ndarray of shape (n_samples,)
            True for rows satisfying both box bounds and integer-coordinate restrictions.
        """

        samples = as_points(points, dimension=self.bounds.dimension)
        accepted = self.bounds.contains(samples)
        if self.has_integer_variables:
            indices = np.asarray(self.integer_variables, dtype=np.int64)
            accepted &= np.all(samples[:, indices] == np.rint(samples[:, indices]), axis=1)
        return accepted

    def require_continuous(self, solver_name: str) -> None:
        """Reject integer metadata for a solver that only handles continuous variables.

        The method raises a ValueError when the problem declares integer coordinates.
        Continuous-only methods cannot enforce discrete coordinate restrictions.

        Parameters
        ----------
        solver_name : str
            Solver label inserted into the error message when integer metadata exists.

        Returns
        -------
        None
            The method returns normally when no integer variables are declared. Otherwise it
            raises ValueError.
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
        """Construct a problem from separate lower and upper vectors.

        The method constructs Bounds from separate lower and upper vectors, then validates the
        complete problem. Using the common constructor keeps shape, integer, and constraint
        composition rules consistent.

        Parameters
        ----------
        objective : ObjectiveFunction
            Objective callback evaluated at points with one sample per row.
        initial_design : object
            Initial design point or starting population with one design per row.
        lower : object
            Per-variable lower bounds.
        upper : object
            Per-variable upper bounds.
        constraints : NonlinearConstraints | None
            Optional nonlinear residual provider evaluated at design rows.
            Sampled residual values belong to ConstraintValues records.
        linear_constraints : LinearConstraints | None
            Optional affine (linear terms plus a constant) residual matrices, kept in their own
            field; :meth:`evaluate_constraints` evaluates them with the nonlinear constraints.
        integer_variables : object | None
            Unique zero-based (first index is 0) indices of variables rounded by :meth:`project`.
        name : str | None
            Name used in validation error messages or plot labels.
        evaluation_budget : EvaluationBudget | None
            Optional total callback row cap for accounted solver invocations.

        Returns
        -------
        OptimizationProblem
            Validated problem with a :class:`Bounds` instance constructed from
            ``lower`` and ``upper``.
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
