"""Define objective callbacks, design bounds, constraint residuals, and callback work limits.

Represent design samples as matrix rows and design variables as columns.
Use nonpositive inequality residuals and zero equality residuals, with explicit acceptance
tolerances.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np

from designopt.core.arrays import BoolArray as BoolArray
from designopt.core.arrays import FloatArray as FloatArray
from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.arrays import IntArray as IntArray
from designopt.core.arrays import as_float_array as _core_as_real_array

_as_real_array = _core_as_real_array


def _as_real_scalar(value: object, *, name: str) -> float:
    """Validate a real scalar before conversion, leaving rules for NaN and infinity markers to
    callers.

    Return one real numeric value converted to float. This conversion to the required numeric type
    is coercion. Validate first so complex values cannot lose their imaginary component during
    conversion.
    The caller decides whether NaN or infinity is meaningful for its specific option.
    """
    array = _as_real_array(value, name=name)
    if array.size != 1:
        raise ValueError(f"{name} must contain one scalar value.")
    return float(array.reshape(-1)[0])


def _normalize_real_fields(record: object) -> None:
    """Normalize declared float controls in data records before their domain checks.

    Convert initialized float controls to real scalars before their individual domain checks.
    Array fields keep separate validators because scalar and array shape requirements differ.

    Array controls retain their owning validation. Scalar infinity and NaN
    rules also remain with the caller; this helper only validates real input
    and a single value, including NumPy and object-array scalar forms.

    A dataclass is a Python data record class whose declared fields define constructor arguments.
    This helper validates scalar fields without changing array-field validation.
    """
    for field in fields(cast(Any, record)):
        value = getattr(record, field.name) if field.init else None
        if field.init and field.type in (float, "float", "float | None") and value is not None:
            object.__setattr__(record, field.name, _as_real_scalar(value, name=field.name))


@runtime_checkable
class ObjectiveFunction(Protocol):
    """A scalar or vectorized objective function with one sample per row.

    Accept design samples in rows and return scalar or per-row objective values.
    The consuming evaluator determines whether objective columns need scalarization.

    Vectorized evaluation accepts several design rows in one call, instead of requiring one call
    per design. This batch computation is vectorization. The evaluator invokes the supplied
    function or object through function-call syntax. This callable serves as its evaluation
    callback.
    """

    def __call__(self, points: FloatArray, /) -> FloatArray | float | PenalizedObjectiveValues:
        """Return objective values for the supplied design rows.

        Keep output rows aligned with input designs so each merit uses the correct model values.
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

    Store one real scalar per design, including positive infinity for barrier rejection.
    Raw objective callbacks still require finite values.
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

        Reject undefined arithmetic and preserve positive infinity as a barrier-domain marker.
        Independent storage prevents callback buffers from changing accepted evaluation evidence.
        """
        values = _as_real_array(self.values, name="penalized objective")
        if values.ndim != 1 or np.any(np.isnan(values)) or np.any(np.isneginf(values)):
            raise ValueError("penalized objective must contain real scalars or positive infinity.")
        object.__setattr__(self, "values", values)
        ImmutableArrayRecord.__post_init__(self)


@runtime_checkable
class ConstraintFunction(Protocol):
    """A scalar or vectorized constraint function.

    Accept design samples in rows and return one residual output group. The consuming constraint
    container determines whether that output group represents inequalities or equalities.

    A residual output group contains related values, such as all inequality residuals. Processing
    several design rows in one call is vectorization. The constraint container invokes the
    supplied function or object through function-call syntax. This callable serves as its
    evaluation callback.
    """

    def __call__(self, points: FloatArray, /) -> FloatArray | float:
        """Return one constraint residual group for the supplied design rows.

        Keep output rows aligned with designs. The consuming container applies inequality or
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


@runtime_checkable
class CombinedConstraintFunction(Protocol):
    """A callback returning inequality and equality residuals.

    Return separate inequality and equality groups for the same design rows.
    One combined call shares model work while preserving both feasibility conventions. The
    evaluator invokes this supplied function or callable object as a callback. A callable supports
    function-call syntax.
    """

    def __call__(self, points: FloatArray, /) -> tuple[FloatArray | float, FloatArray | float]:
        """Return inequality and equality residual groups from one model evaluation.

        Share callback work for both groups while preserving their separate feasibility rules.
        Inequalities require nonpositive residuals; equalities require zero within their tolerances.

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

    Return finite coefficient rows with one column per design variable.
    None or an empty vector becomes an empty group with the declared design width.
    """

    if value is None:
        return np.empty((0, dimension), dtype=np.float64)
    matrix = _as_real_array(value, name=name)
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

    Return a finite flattened vector with one value per coefficient row.
    Matching widths keep each residual paired with its own right-hand side.
    """

    if value is None:
        result = np.empty(0, dtype=np.float64)
    else:
        result = _as_real_array(value, name=name).reshape(-1)
    if result.size != rows:
        raise ValueError(f"{name} must contain one value per constraint row.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")
    return result


def as_float_array(value: object, *, ndim: int | None = None, name: str = "value") -> FloatArray:
    """Convert a numeric value to a finite float array and validate its rank.

    Return a finite real floating-point array with the supplied shape.
    Reject complex or invalid numeric inputs before conversion and apply the optional rank
    requirement afterward.

    The array rank is its number of dimensions: zero for a scalar, one for a vector, and two for a
    matrix. Conversion to the required float element type is numeric coercion.

    Parameters
    ----------
    value : object
        Numeric scalar or array converted with ``numpy.asarray``.
    ndim : int | None
        Required number of array dimensions; no array-dimension restriction is applied when omitted.
    name : str
        Name used in validation error messages or plot labels.

    Returns
    -------
    ndarray
        Finite float representation with the input shape preserved.
    """

    array = _as_real_array(value, name=name)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions; got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def as_points(value: object, *, dimension: int | None = None, name: str = "points") -> FloatArray:
    """Return a two-dimensional point array with one sample per row.

    Return finite real design samples as a two-dimensional matrix.
    Convert a vector to one design row so downstream callbacks use consistent sample orientation.
    This row has a singleton sample dimension, meaning the sample axis has length one.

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

    points = _as_real_array(value, name=name)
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

    Store ordered closed intervals for each design coordinate, allowing outward infinite limits.
    NaN and inward infinite limits cannot describe valid coordinate intervals.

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

        Require matching dimensions and allow infinity only at outward endpoints.
        Fixed intervals remain valid because projection can keep a coordinate constant.
        """
        lower = _as_real_array(self.lower, name="lower").reshape(-1)
        upper = _as_real_array(self.upper, name="upper").reshape(-1)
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

        Return the common number of lower and upper bound entries.
        Each entry defines one design coordinate.

        Returns
        -------
        int
            Number of entries in the lower and upper bound vectors.
        """

        return int(self.lower.size)

    @property
    def width(self) -> FloatArray:
        """Per-variable design-space widths.

        Subtract each lower limit from its corresponding upper limit.
        Unbounded coordinate intervals can therefore have infinite width.

        Returns
        -------
        ndarray of shape (n_dimensions,)
            Elementwise ``upper - lower`` widths, which may be infinite.
        """

        return self.upper - self.lower

    def clip(self, points: object) -> FloatArray:
        """Clip one or more points to the bounds.

        Return design rows after replacing values below or above their coordinate limits.
        Elementwise clipping projects each coordinate independently onto its closed interval.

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

    def contains(self, points: object, *, tolerance: float = 0.0) -> BoolArray:
        """Return one containment flag per supplied point.

        Check every coordinate in each design row against lower and upper limits expanded by
        tolerance.
        A row belongs to the box only when all coordinate comparisons pass.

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

    def maximum_step(self, points: object, directions: object) -> FloatArray:
        """Largest nonnegative step along each direction that remains bounded.

        Return the smallest bound-crossing step among moving coordinates in each row.
        Positive directions use upper bounds and negative directions use lower bounds.
        Return zero for an all-zero direction, and never return a negative step.
        Starting points must already satisfy the bounds. This calculation does not check or repair
        them.
        A zero result therefore does not certify an out-of-bounds starting point.

        If either input has one row, reuse it across the other input rows. Its length-one sample
        axis is a singleton dimension. This repetition implements row broadcasting.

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

    Store finite inequality and equality matrices with matching sample counts and optional
    per-column tolerances.
    Keeping source tolerances prevents combined residual groups from weakening the acceptance rules
    of another group.

    Apply one supplied tolerance value to every residual column. Reusing the scalar across columns
    is broadcasting.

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
        A scalar broadcasts. Omitted limits use ``1e-6`` in :meth:`feasible`.
    """

    inequality: FloatArray
    equality: FloatArray
    inequality_tolerance: FloatArray | float | None = None
    equality_tolerance: FloatArray | float | None = None

    @classmethod
    def empty(cls, sample_count: int) -> ConstraintValues:
        """Construct empty constraint values for a sample batch.

        Return zero-column inequality and equality matrices for the requested number of samples.
        These empty groups represent absent constraints without losing sample alignment.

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

        Require both residual families to share the same sample count.
        Broadcast scalar tolerances to columns so combined sources keep their own acceptance rules.
        """
        inequality = _as_real_array(self.inequality, name="inequality")
        equality = _as_real_array(self.equality, name="equality")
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
            tolerance = _as_real_array(value, name=name).reshape(-1)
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

        Return the shared number of inequality and equality rows.
        Construction requires both groups to describe the same design samples.

        Returns
        -------
        int
            Shared row count of the inequality and equality matrices.
        """

        return int(self.inequality.shape[0])

    def feasible(self, tolerance: float | None = None) -> BoolArray:
        """Return feasibility flags under the standard residual convention.

        Return true for rows whose inequalities and equality magnitudes meet their acceptance
        limits.
        Use an explicit tolerance when supplied; otherwise preserve each source tolerance and its
        default.

        Parameters
        ----------
        tolerance : float | None
            Maximum inequality residual and maximum absolute equality residual
            accepted as feasible. An explicit value overrides source tolerances.
            Omitted, use each column's source tolerance, or ``1e-6`` when absent.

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
        inequality_ok = np.all(
            self.inequality <= (1e-6 if inequality_limit is None else inequality_limit), axis=1
        )
        equality_ok = np.all(
            np.abs(self.equality) <= (1e-6 if equality_limit is None else equality_limit), axis=1
        )
        return inequality_ok & equality_ok

    def violation(self, tolerance: float | None = 0.0) -> FloatArray:
        """Return a nonnegative aggregate violation for each sample.

        Sum positive inequality excesses and absolute equality excesses after applying the requested
        allowance.
        Satisfied residuals contribute zero, so the result measures violation without negative
        cancellation.

        Parameters
        ----------
        tolerance : float | None
            Residual allowance subtracted before positive inequality and
            absolute-equality excesses are accumulated. Default zero retains
            raw aggregate violation. None uses each column's source tolerance,
            falling back to ``1e-6`` when source evidence is absent.

        Returns
        -------
        ndarray of shape (n_samples,)
            Sum of inequality excess and absolute equality excess beyond tolerance.
        """

        if tolerance is not None:
            tolerance = _as_real_scalar(tolerance, name="tolerance")
            if tolerance < 0.0 or not np.isfinite(tolerance):
                raise ValueError("tolerance must be finite and nonnegative.")
        inequality_limit = self.inequality_tolerance if tolerance is None else tolerance
        equality_limit = self.equality_tolerance if tolerance is None else tolerance
        inequality = np.sum(
            np.maximum(
                self.inequality - (1e-6 if inequality_limit is None else inequality_limit), 0.0
            ),
            axis=1,
        )
        equality = np.sum(
            np.maximum(
                np.abs(self.equality) - (1e-6 if equality_limit is None else equality_limit), 0.0
            ),
            axis=1,
        )
        return np.asarray(inequality + equality, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class LinearConstraints(ImmutableArrayRecord):
    """Linear residuals ``A @ x - b <= 0`` and ``Aeq @ x - beq == 0``.

    Store affine (linear terms plus a constant) coefficients and one finite nonnegative tolerance.
    Evaluate inequalities and equalities separately because their residual acceptance rules differ.

    Attributes
    ----------
    dimension : int
        Number of design coordinates shared by both coefficient matrices.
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
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Validate affine constraint dimensions, right-hand sides, and residual tolerance.

        Normalize absent families to zero-row matrices and require finite matching coefficient data.
        One coefficient row defines one residual column when design rows are evaluated.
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

    def evaluate(self, points: object) -> ConstraintValues:
        """Evaluate both linear residual families for a batch with one sample per row.

        Return points @ A.T - b and points @ Aeq.T - beq with the source tolerance attached.
        Matrix multiplication evaluates all design rows without invoking a user callback.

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

        samples = as_points(points, dimension=self.dimension)
        inequality_matrix = np.asarray(self.inequality_matrix, dtype=np.float64)
        inequality_rhs = np.asarray(self.inequality_rhs, dtype=np.float64)
        equality_matrix = np.asarray(self.equality_matrix, dtype=np.float64)
        equality_rhs = np.asarray(self.equality_rhs, dtype=np.float64)
        inequality = samples @ inequality_matrix.T - inequality_rhs
        equality = samples @ equality_matrix.T - equality_rhs
        return ConstraintValues(
            inequality=inequality,
            equality=equality,
            inequality_tolerance=self.tolerance,
            equality_tolerance=self.tolerance,
        )


@dataclass(frozen=True, slots=True)
class NonlinearConstraints:
    """Explicit callbacks for nonlinear inequality and equality residuals.

    Store separate residual callbacks or one combined callback, with a finite nonnegative tolerance.
    Reject mixed combined and separate callback definitions to avoid ambiguous output sources.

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
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Validate the acceptance tolerance and reject ambiguous callback sources.

        Require a finite nonnegative tolerance and separate or combined callback definitions.
        Mixing both definitions would leave the residual source unclear.
        """
        _normalize_real_fields(self)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("constraint tolerance must be finite and nonnegative.")
        if self.combined is not None and (self.inequality is not None or self.equality is not None):
            raise ValueError("combined constraints cannot be mixed with separate callbacks.")

    @property
    def callback_count(self) -> int:
        """Number of independent user callbacks invoked for each evaluated row.

        Count user callback sources, with a combined nonlinear callback counting once.
        Structured linear arithmetic does not contribute callback work.

        Returns
        -------
        int
            Nonlinear callbacks per evaluated row. Structured linear arithmetic adds zero.
        """
        if isinstance(self.combined, _CombinedConstraints):
            nonlinear = self.combined.nonlinear
            return 0 if nonlinear is None else nonlinear.callback_count
        if self.combined is not None:
            return 1
        return int(self.inequality is not None) + int(self.equality is not None)

    def evaluate(self, points: object) -> ConstraintValues:
        """Evaluate constraints and normalize their layout with one sample per row.

        Invoke the configured residual callbacks and normalize both outputs to finite design-row
        matrices.
        Attach the source acceptance tolerance so later feasibility checks preserve the callback
        rules.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.

        Returns
        -------
        ConstraintValues
            Normalized finite inequality and equality matrices with one row per point.
        """

        samples = as_points(points)
        sample_count = samples.shape[0]
        if isinstance(self.combined, _CombinedConstraints):
            return self.combined.evaluate(samples)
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
        return ConstraintValues(
            inequality=inequality,
            equality=equality,
            inequality_tolerance=self.tolerance,
            equality_tolerance=self.tolerance,
        )


def _normalize_constraint_output(
    value: object | None, *, sample_count: int, name: str
) -> FloatArray:
    """Normalize finite real residuals, retaining known width for empty batches.

    Return a finite real residual matrix with one row per requested sample.
    Preserve declared matrix width for empty batches, while None and the empty vector denote an
    absent output group.

    ``None`` and the one-dimensional empty shorthand denote an absent output group.
    Supplied matrices must have one row per requested sample, including empty
    matrices. Scalars are accepted only for one sample; vectors describe one
    column per sample or, for one sample, multiple constraint columns.
    """
    if value is None:
        return np.empty((sample_count, 0), dtype=np.float64)
    array = _as_real_array(value, name=name)
    if array.ndim == 1 and array.size == 0:
        return np.empty((sample_count, 0), dtype=np.float64)
    if array.ndim == 0:
        if sample_count != 1:
            raise ValueError(f"{name} constraint returned one value for {sample_count} samples.")
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        if array.size == sample_count:
            array = array.reshape(sample_count, 1)
        elif sample_count == 1:
            array = array.reshape(1, -1)
        else:
            raise ValueError(f"{name} constraint returned an incompatible vector.")
    if array.ndim != 2 or array.shape[0] != sample_count:
        raise ValueError(f"{name} constraint must return one row per sample.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} constraint returned non-finite values.")
    return array


def normalize_constraint_matrix(
    values: object | None, sample_count: int, *, name: str = "constraint"
) -> FloatArray:
    """Normalize a callback residual output group to a finite matrix with one sample per row.

    Validate the sample count and normalize one residual group to design rows.
    Sample alignment prevents residuals from being assigned to the wrong design.

    Parameters
    ----------
    values : object | None
        Scalar, vector, or matrix residual output. ``None`` and ``[]`` are absent
        channels; a matrix keeps its declared width even when there are no rows.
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
class _CombinedConstraints:
    """Keep independent constraint sources recoverable when a problem is copied.

    Keep linear and nonlinear sources separate while exposing their combined residuals.
    Rebuilding a problem can then avoid duplicating affine (linear terms plus a constant)
    constraints.
    """

    linear: LinearConstraints
    nonlinear: NonlinearConstraints | None

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return concatenated linear and nonlinear residuals with one sample per row.

        Concatenate linear and nonlinear residual columns for each design row.
        An absent nonlinear source leaves the linear residuals unchanged.
        """
        linear = self.linear.evaluate(points)
        if self.nonlinear is None:
            return linear.inequality, linear.equality
        nonlinear = self.nonlinear.evaluate(points)
        return (
            np.hstack((linear.inequality, nonlinear.inequality)),
            np.hstack((linear.equality, nonlinear.equality)),
        )

    def evaluate(self, points: FloatArray) -> ConstraintValues:
        """Concatenate residual evidence without weakening either source tolerance.

        Concatenate both residual groups with their individual source tolerances.
        Per-column tolerance evidence prevents the larger source tolerance from weakening the
        stricter source.
        """
        linear = self.linear.evaluate(points)
        nonlinear = (
            ConstraintValues.empty(points.shape[0])
            if self.nonlinear is None
            else self.nonlinear.evaluate(points)
        )
        return ConstraintValues(
            np.hstack((linear.inequality, nonlinear.inequality)),
            np.hstack((linear.equality, nonlinear.equality)),
            np.concatenate(
                (
                    np.full(linear.inequality.shape[1], self.linear.tolerance),
                    np.asarray(nonlinear.inequality_tolerance)
                    if nonlinear.inequality_tolerance is not None
                    else np.full(nonlinear.inequality.shape[1], 1e-6),
                )
            ),
            np.concatenate(
                (
                    np.full(linear.equality.shape[1], self.linear.tolerance),
                    np.asarray(nonlinear.equality_tolerance)
                    if nonlinear.equality_tolerance is not None
                    else np.full(nonlinear.equality.shape[1], 1e-6),
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationBudget:
    """Optional hard limits on actual objective and constraint callback rows.

    Set independent optional hard caps on objective and constraint callback rows.
    Reserve whole batches before model evaluation so a rejected batch does not partially consume its
    request.

    The budget measures design rows passed to callbacks, rather than elapsed time or retained
    history size.

    Parameters
    ----------
    objective : int | None
        Maximum design rows sent to objective callbacks, or unlimited when None.
    constraints : int | None
        Maximum rows sent to constraint callbacks, counted separately per
        independent callback. Linear arithmetic is excluded. None is unlimited.

    Notes
    -----
    Whole callback batches are reserved before invocation. A batch that does
    not fit raises ``EvaluationBudgetExceededError`` without partial evaluation.
    Callback-accounted solvers include initialization, probes, nested work,
    and final checks. Work performed inside the supplied function and later plot evaluations
    are outside this boundary. Defaults preserve unlimited work.
    """

    objective: int | None = None
    constraints: int | None = None

    def __post_init__(self) -> None:
        """Require optional nonnegative integer row caps.

        Accept nonnegative integer limits or None and reject boolean limits.
        A discrete row cap measures work rather than a truth-valued option.
        """
        for name in ("objective", "constraints"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
            ):
                raise ValueError(f"evaluation_budget {name} must be a nonnegative integer or None.")


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationProblem(ImmutableArrayRecord):
    """A bounded callable optimization problem.

    Store a validated starting design, objective, bounds, constraints, and integer coordinate
    metadata.
    Compose linear and nonlinear sources while preserving their individual acceptance tolerances.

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
        Linear sources are combined with this provider while preserving source tolerances.
    linear_constraints : LinearConstraints | None
        Optional affine (linear terms plus a constant) residual coefficients merged with the
        nonlinear constraint sources.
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
        """Validate starting designs and compose constraint and integer-coordinate metadata.

        Require starts inside bounds and an admissible integer for each declared integer index.
        Keep linear and nonlinear sources recoverable when a problem is rebuilt.
        Their per-column acceptance limits prevent composition from weakening a stricter constraint.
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
        if self.linear_constraints is not None:
            if self.linear_constraints.dimension != self.bounds.dimension:
                raise ValueError("linear constraints and bounds have incompatible dimensions.")
            nonlinear = self.constraints
            linear = self.linear_constraints

            if nonlinear is not None and isinstance(nonlinear.combined, _CombinedConstraints):
                nonlinear = nonlinear.combined.nonlinear
            combined = _CombinedConstraints(linear, nonlinear)

            tolerance = max(
                linear.tolerance,
                0.0 if nonlinear is None else nonlinear.tolerance,
            )
            object.__setattr__(
                self,
                "constraints",
                NonlinearConstraints(combined=combined, tolerance=tolerance),
            )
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
    def has_integer_variables(self) -> bool:
        """Whether any zero-based (first index is 0) variable index is constrained to integer
        values.

        Return whether the problem declares any integer coordinate indices.
        An empty index array describes a continuous problem.

        Returns
        -------
        bool
            True when at least one zero-based integer-variable index is declared.
        """

        return bool(np.asarray(self.integer_variables).size)

    def project(self, points: object) -> FloatArray:
        """Clip points to the bounds and round declared integer variables.

        Clip design rows and round declared integer coordinates to the nearest admissible integer.
        The final integer interval uses ceil(lower) and floor(upper) so rounded coordinates remain
        inside bounds.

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

    def domain_contains(self, points: object) -> BoolArray:
        """Check box bounds and declared integer restrictions without repairing designs.

        Return one boolean per design row. A row is accepted only when every coordinate lies
        inside its original bounds and every declared integer coordinate is an integer.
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

        Raise a ValueError when the problem declares integer coordinates.
        Continuous-only methods cannot enforce discrete coordinate restrictions.

        Parameters
        ----------
        solver_name : str
            Solver label inserted into the error message when integer metadata exists.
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
        initial_design: object,
        lower: object,
        upper: object,
        *,
        constraints: NonlinearConstraints | None = None,
        linear_constraints: LinearConstraints | None = None,
        integer_variables: object | None = None,
        name: str | None = None,
        evaluation_budget: EvaluationBudget | None = None,
    ) -> OptimizationProblem:
        """Construct a problem from separate lower and upper vectors.

        Construct Bounds from separate lower and upper vectors, then validate the complete problem.
        Using the common constructor keeps shape, integer, and constraint composition rules
        consistent.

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
            Optional affine (linear terms plus a constant) residual matrices merged with
            nonlinear constraints.
        integer_variables : object | None
            Unique zero-based (first index is 0) indices of variables rounded by :meth:`project`.
        name : str | None
            Name used in validation error messages or plot labels.
        evaluation_budget : EvaluationBudget | None
            Optional actual callback row caps for accounted solver invocations.

        Returns
        -------
        OptimizationProblem
            Validated problem with a :class:`Bounds` instance constructed from
            ``lower`` and ``upper``.
        """

        return cls(
            objective=objective,
            initial_design=_as_real_array(initial_design, name="initial_design"),
            bounds=Bounds(_as_real_array(lower, name="lower"), _as_real_array(upper, name="upper")),
            constraints=constraints,
            linear_constraints=linear_constraints,
            integer_variables=(
                None if integer_variables is None else np.asarray(integer_variables)
            ),
            name=name,
            evaluation_budget=evaluation_budget,
        )
