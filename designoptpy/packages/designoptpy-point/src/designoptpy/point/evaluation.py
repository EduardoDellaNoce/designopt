# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Merit evaluation: objective scalarization and constraint terms.

An optimizer compares designs by one scalar per design row: the merit.
:class:`ObjectiveEvaluator` computes it from the callbacks of an optimization problem in
two stages.

Scalarization reduces the objective columns of a row to one value. One column passes
through. Several columns go to ``EvaluationOptions.scalarizer``, or to the row sum. The
scalarizers :func:`scalarize_linear`, :func:`scalarize_quadratic`, and
:func:`scalarize_worst_case` first replace each column by one term, which the targets of
:class:`ScalarizationOptions` select. These targets apply to the objective outputs, not to
the design coordinates.

Constraint terms then add the constraint treatment of :class:`EvaluationOptions`. With the
inequality residuals g (satisfied when g <= 0), the equality residuals h, and the penalty
constant c, the merit is::

    merit = scalarized objective
            + lambda_g @ g + lambda_h @ h                 (Lagrange multiplier terms)
            + w_g @ max(g, 0) + w_h @ abs(h)              (merit-weight terms)
            + c * barrier + (penalty_g + penalty_h) / c   (only for c > 0)

- A penalty grows with the constraint violation and is zero for a satisfied constraint. It
  admits infeasible designs, but makes them worse.
- A barrier is finite only in the strict interior g < 0 and grows without bound toward the
  boundary. It keeps a search inside the feasible set.
- The penalty weight is 1 / c and the barrier weight is c. A smaller c therefore enforces
  the penalties more strongly and lets a barrier solution move closer to the boundary.
- A multiplier term adds a fixed price per unit of residual. A merit-weight term adds a
  fixed price per unit of violation.

The module docstring of :mod:`designoptpy.point.problem` defines feasible, and
:mod:`designoptpy.point.results` defines the constraint witness: the constraint values of the
same callback batch as an objective value.

Positive infinity is a valid merit: a saturated value that ranks a row after every finite
merit. It comes from a barrier at or beyond its boundary, from a penalty or a sum of finite
terms that overflows, or from a :class:`~designoptpy.point.problem.PenalizedObjectiveValues`
objective of a nested evaluator. NaN and negative infinity in a merit are errors. Raw
objective and constraint outputs must be finite.

On request, the evaluator keeps a decomposition record
(:class:`~designoptpy.point.results.ObjectiveEvaluation`) of each row: the raw objectives,
the scalarized objective, the constraint values, and each penalty and barrier term. It
shows why a merit differs from the raw objective.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.point.problem import (
    ConstraintValues,
    OptimizationProblem,
    PenalizedObjectiveValues,
    _normalize_constraint_output,
    _normalize_real_fields,
    as_points,
)
from designoptpy.point.results import ObjectiveEvaluation, ObjectiveEvaluationBatch

type Scalarizer = Callable[[FloatArray], FloatArray]
type PenaltyFunction = Callable[[FloatArray], FloatArray]


def evaluate_optimization_constraint(
    constraint_function: Callable[..., object],
    design_sample: object,
    /,
    *args: object,
    **kwargs: object,
) -> tuple[FloatArray, FloatArray, bool]:
    """Call a constraint callback once and split its output into inequality and equality residuals.

    The callback returns either one array, the inequality residuals, or a two-item tuple
    (inequality, equality). Inequality and equality residuals stay separate because they have
    different feasibility conditions.

    Parameters
    ----------
    constraint_function : Callable[..., object]
        Constraint callback, called as ``constraint_function(samples, *args, **kwargs)``.
    design_sample : object
        One design vector or design rows, shape (n_samples, n_variables).
    *args, **kwargs : object
        Extra arguments passed to the callback after the design rows.

    Returns
    -------
    tuple[FloatArray, FloatArray, bool]
        Inequality and equality residuals, each with ``n_samples`` rows, and True when the
        callback returned only the inequality array. An absent group has zero columns.

    Raises
    ------
    TypeError
        ``constraint_function`` is not callable.
    ValueError
        The callback returns a tuple of another length, or residuals that are not finite or do
        not align with ``n_samples`` rows.
    """

    if not callable(constraint_function):
        raise TypeError("constraint_function must be callable.")
    samples = as_points(design_sample)
    raw = constraint_function(samples, *args, **kwargs)
    if isinstance(raw, tuple):
        if len(raw) != 2:
            raise ValueError("constraint_function must return one array or a two-item tuple.")
        inequality_raw, equality_raw = raw
        single_output = False
    else:
        inequality_raw = raw
        equality_raw = np.empty((samples.shape[0], 0), dtype=np.float64)
        single_output = True
    inequality = _normalize_constraint_output(
        as_float_array(inequality_raw, name="inequality"),
        sample_count=samples.shape[0],
        name="inequality",
    )
    equality = _normalize_constraint_output(
        as_float_array(equality_raw, name="equality"),
        sample_count=samples.shape[0],
        name="equality",
    )
    return inequality, equality, single_output


@dataclass(frozen=True, slots=True, eq=False)
class ScalarizationOptions(ImmutableArrayRecord):
    """Targets and weights that select and weight one term per objective column.

    Each field is a scalar, which applies to every objective column, or a vector with one value
    per column. A target is defined when it is not NaN. For each column, scalarization selects
    one term in this priority:

    1. With a defined lower or upper limit: the limit violation, or the sum of both violations
       when both limits are defined.
    2. Otherwise, with a defined nominal target: the nominal deviation.
    3. Otherwise: the raw objective value.

    A column with a limit therefore measures only target satisfaction. It does not also
    minimize the raw value.

    Attributes
    ----------
    weights : FloatArray | None, default=None
        Finite weight of each column, of either sign. None gives 1. A zero weight gives the
        exact term 0.0 in every defined term family.
    normalization : FloatArray | None, default=None
        Positive finite divisor of the lower and upper violations; the nominal and raw terms do
        not use it. None derives it from the targets: the first positive finite value of
        ``upper - lower``, ``abs(upper)``, ``abs(lower)``, and ``abs(nominal)``, else 1.
    nominal : FloatArray | None, default=None
        Nominal target of the deviation ``abs(value - nominal)``. NaN gives no nominal term.
        Infinity is rejected.
    lower : FloatArray | None, default=None
        Lower limit of the violation ``max(lower - value, 0) / normalization``. NaN gives no
        lower term. Negative infinity defines a term that is always zero. Positive infinity is
        rejected.
    upper : FloatArray | None, default=None
        Upper limit of the violation ``max(value - upper, 0) / normalization``. NaN gives no
        upper term. Positive infinity defines a term that is always zero. Negative infinity is
        rejected. A finite upper limit must not be below its finite lower limit.

    Raises
    ------
    ValueError
        A field is empty or has more than one axis, a weight or divisor is not finite, a
        divisor is not positive, a target holds a rejected infinity, ``lower`` and ``upper``
        have incompatible widths, or a finite lower limit exceeds its finite upper limit.

    Examples
    --------
    With a nominal target and both limits, the limits decide. The value 3 lies inside
    [1, 5], so its term is zero, although it deviates from the nominal value 2. The value 6
    exceeds the upper limit by 1, and the derived divisor is ``5 - 1 = 4``.

    >>> import numpy as np
    >>> options = ScalarizationOptions(nominal=2.0, lower=1.0, upper=5.0)
    >>> scalarize_linear(np.array([[3.0], [6.0]]), options)
    array([0.  , 0.25])
    """

    weights: FloatArray | None = None
    normalization: FloatArray | None = None
    nominal: FloatArray | None = None
    lower: FloatArray | None = None
    upper: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        for name in ("weights", "normalization", "nominal", "lower", "upper"):
            value = getattr(self, name)
            if value is None:
                continue
            array = as_float_array(value, name=name)
            if array.ndim > 1 or array.size == 0:
                raise ValueError(f"{name} must be a nonempty scalar or vector.")
            if name in ("weights", "normalization") and not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must contain only finite values.")
            if name == "normalization" and np.any(array <= 0.0):
                raise ValueError("normalization factors must be positive.")
            if name == "nominal" and np.any(np.isinf(array)):
                raise ValueError("nominal must contain finite values or NaN sentinels.")
            if name == "lower" and np.any(np.isposinf(array)):
                raise ValueError("lower must not contain positive infinity.")
            if name == "upper" and np.any(np.isneginf(array)):
                raise ValueError("upper must not contain negative infinity.")
            object.__setattr__(self, name, array)
        if self.lower is not None and self.upper is not None:
            try:
                lower, upper = np.broadcast_arrays(self.lower, self.upper)
            except ValueError as error:
                raise ValueError("lower and upper target widths are incompatible.") from error
            paired = np.isfinite(lower) & np.isfinite(upper)
            if np.any(lower[paired] > upper[paired]):
                raise ValueError("lower targets must not exceed upper targets.")
        ImmutableArrayRecord.__post_init__(self)


# The scalarization functions share this default record. It is immutable, so sharing is safe.
_DEFAULT_SCALARIZATION = ScalarizationOptions()


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationOptions(ImmutableArrayRecord):
    """Scalarization and constraint terms of the merit of :class:`ObjectiveEvaluator`.

    The module docstring gives the merit formula. The defaults add no constraint term, so the
    merit is the scalarized objective.

    Attributes
    ----------
    scalarizer : Scalarizer | None, default=None
        Function that maps the objective matrix, shape (n_samples, n_objectives), to one finite
        value per row. It runs only when the objective has more than one column. None uses the
        row sum, which equals :func:`scalarize_linear` with default options.
    penalty_constant : float, default=0.0
        Finite constant c >= 0. For c > 0 the merit adds ``c * barrier`` and
        ``(inequality_penalty + equality_penalty) / c``. Zero adds neither; the multiplier and
        merit-weight terms still apply. With c = 0, the evaluations that return only values do
        not call the penalty and barrier policies. The evaluations that keep records still call
        them for the decomposition.
    inequality_penalty : PenaltyFunction | None, default=None
        Penalty of the inequality residuals: shape (n_samples, n_inequalities) in and out,
        finite values or positive infinity (a saturated penalty). The evaluator sums the
        columns of each row. None uses :func:`squared_inequality_penalty`.
    equality_penalty : PenaltyFunction | None, default=None
        Penalty of the equality residuals, with the contract of ``inequality_penalty``. None
        uses :func:`squared_equality_penalty`.
    inequality_barrier : PenaltyFunction | None, default=None
        Barrier of the inequality residuals, for example :func:`logarithmic_barrier`. It
        replaces the inequality penalty, so it applies only when ``inequality_penalty`` is None.
        It returns finite values, or positive infinity, which rejects the row when c > 0.
    inequality_lagrange, equality_lagrange : FloatArray | float, default=0.0
        Finite Lagrange multipliers of either sign, one scalar or one value per residual
        column.
    inequality_merit_weight, equality_merit_weight : FloatArray | float, default=0.0
        Finite nonnegative weights of ``max(g, 0)`` and ``abs(h)``, one scalar or one value per
        residual column.

    Raises
    ------
    ValueError
        ``penalty_constant`` is negative or not finite, a multiplier or merit weight is empty,
        has more than one axis, or is not finite, or a merit weight is negative.
    TypeError
        A supplied scalarizer, penalty, or barrier is not callable.

    Notes
    -----
    A merit-weight term exists to penalize violation. A negative weight would reward a larger
    violation and make the merit unbounded below along infeasible directions. A Lagrange
    multiplier estimate can have either sign at a stationary point, so the multipliers keep
    their sign.
    """

    scalarizer: Scalarizer | None = None
    penalty_constant: float = 0.0
    inequality_penalty: PenaltyFunction | None = None
    equality_penalty: PenaltyFunction | None = None
    inequality_barrier: PenaltyFunction | None = None
    inequality_lagrange: FloatArray | float = 0.0
    equality_lagrange: FloatArray | float = 0.0
    inequality_merit_weight: FloatArray | float = 0.0
    equality_merit_weight: FloatArray | float = 0.0

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not np.isfinite(self.penalty_constant) or self.penalty_constant < 0.0:
            raise ValueError("penalty_constant must be finite and nonnegative.")
        for name in (
            "scalarizer",
            "inequality_penalty",
            "equality_penalty",
            "inequality_barrier",
        ):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable when supplied.")
        for name in (
            "inequality_lagrange",
            "equality_lagrange",
            "inequality_merit_weight",
            "equality_merit_weight",
        ):
            values = as_float_array(getattr(self, name), name=name)
            if values.size == 0 or values.ndim > 1 or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain finite scalar or vector values.")
            object.__setattr__(self, name, values)
        # A merit weight penalizes violation; a negative weight would reward it.
        for name in ("inequality_merit_weight", "equality_merit_weight"):
            if np.any(np.asarray(getattr(self, name)) < 0.0):
                raise ValueError("merit weights must be finite and nonnegative.")
        ImmutableArrayRecord.__post_init__(self)


def squared_inequality_penalty(values: FloatArray) -> FloatArray:
    """Return ``max(values, 0)**2`` element by element: the default inequality penalty.

    Parameters
    ----------
    values : FloatArray
        Inequality residuals of any shape; a positive entry is a violation.

    Returns
    -------
    FloatArray
        Squared positive parts, with the shape of ``values``. A residual above about 1.3e154
        overflows to positive infinity without a warning. This saturated penalty keeps the
        order: the row is worse than every row with a finite penalty.
    """

    with np.errstate(over="ignore"):
        return np.maximum(as_float_array(values, name="values"), 0.0) ** 2


def squared_equality_penalty(values: FloatArray) -> FloatArray:
    """Return ``values**2`` element by element: the default equality penalty.

    Parameters
    ----------
    values : FloatArray
        Equality residuals of any shape; both signs are violations.

    Returns
    -------
    FloatArray
        Squared residuals, with the shape of ``values``. A residual above about 1.3e154 in
        magnitude overflows to positive infinity without a warning, as in
        :func:`squared_inequality_penalty`.
    """

    with np.errstate(over="ignore"):
        return as_float_array(values, name="values") ** 2


def logarithmic_barrier(values: FloatArray) -> FloatArray:
    """Return ``-log(-values)`` for negative residuals and positive infinity elsewhere.

    The barrier is finite only in the strict interior and grows without bound toward the
    boundary ``values = 0``.

    Parameters
    ----------
    values : FloatArray
        Inequality residuals of any shape; a strictly negative entry is strictly feasible.

    Returns
    -------
    FloatArray
        Barrier values, with the shape of ``values``: positive infinity for a zero or positive
        residual.
    """

    values = as_float_array(values, name="values")
    result = np.full(values.shape, np.inf, dtype=np.float64)
    feasible = values < 0.0
    result[feasible] = -np.log(-values[feasible])
    return result


def inverse_barrier(values: FloatArray) -> FloatArray:
    """Return ``-1 / values`` for negative residuals and positive infinity elsewhere.

    The barrier is positive in the strict interior and grows without bound toward the boundary
    ``values = 0``.

    Parameters
    ----------
    values : FloatArray
        Inequality residuals of any shape; a strictly negative entry is strictly feasible.

    Returns
    -------
    FloatArray
        Barrier values, with the shape of ``values``: positive infinity for a zero or positive
        residual.
    """

    values = as_float_array(values, name="values")
    result = np.full(values.shape, np.inf, dtype=np.float64)
    feasible = values < 0.0
    result[feasible] = -1.0 / values[feasible]
    return result


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ObjectiveBaseTerms(ImmutableArrayRecord):
    """The four weighted term families of each objective column and the masks of defined targets.

    :func:`objective_base_terms` returns this record. A mask is ``~isnan(target)`` of the
    expanded target, so it depends only on the options: a term-definition mask. NaN declares
    "no target", not "unobserved value". An undefined target gives NaN entries in its term
    matrix. A defined target gives no NaN entry: a zero-weight column holds exactly 0.0, also
    where the unweighted term overflows. A mask does not certify a finite term: a nonzero
    weight times an overflowing deviation is infinite.

    Attributes
    ----------
    raw : FloatArray
        Weight times the objective value, shape (n_samples, n_objectives).
    nominal : FloatArray
        Weight times ``abs(value - nominal)``, shape (n_samples, n_objectives).
    lower : FloatArray
        Weight times ``max(lower - value, 0) / normalization``, shape
        (n_samples, n_objectives). A lower limit of negative infinity gives zero.
    upper : FloatArray
        Weight times ``max(value - upper, 0) / normalization``, shape
        (n_samples, n_objectives). An upper limit of positive infinity gives zero.
    has_nominal, has_lower, has_upper : BoolArray
        True where the column has a defined nominal target, lower limit, or upper limit
        (infinite limits included), shape (n_objectives,).
    """

    raw: FloatArray
    nominal: FloatArray
    lower: FloatArray
    upper: FloatArray
    has_nominal: BoolArray
    has_lower: BoolArray
    has_upper: BoolArray


def objective_base_terms(
    values: FloatArray, options: ScalarizationOptions | None = None
) -> ObjectiveBaseTerms:
    """Return the weighted raw, nominal, lower, and upper terms of each objective column.

    :class:`ObjectiveBaseTerms` describes the terms and the masks. The function sets the
    entries of a zero-weight column to 0.0 directly instead of computing ``0 * deviation``, so
    an overflowing deviation such as ``1e308 - (-1e308)`` gives no NaN and no NumPy warning.

    Parameters
    ----------
    values : FloatArray
        Finite objective values, shape (n_samples, n_objectives). A vector is one objective
        column. Zero rows are allowed.
    options : ScalarizationOptions | None
        Targets and weights. None uses ``ScalarizationOptions()``.

    Returns
    -------
    ObjectiveBaseTerms
        Term matrices of shape (n_samples, n_objectives) and masks of shape (n_objectives,).

    Raises
    ------
    ValueError
        The values are not a finite matrix, a row has no column, a vector option has another
        number of values than columns, a divisor is not positive and finite, or a finite lower
        target exceeds its upper target.
    """

    options = _DEFAULT_SCALARIZATION if options is None else options
    base = as_float_array(values, name="values")
    if base.ndim == 1:
        base = base.reshape(-1, 1)
    if base.ndim != 2 or not np.all(np.isfinite(base)):
        raise ValueError("values must be a finite sample-major objective matrix.")
    if base.shape[0] and base.shape[1] == 0:
        raise ValueError("objective must contain at least one column.")
    objective_count = base.shape[1]
    weights = _vector_option(options.weights, objective_count, 1.0)
    supplied = (
        None
        if options.normalization is None
        else _vector_option(options.normalization, objective_count, 1.0)
    )
    nominal = _vector_option(options.nominal, objective_count, np.nan)
    lower = _vector_option(options.lower, objective_count, np.nan)
    upper = _vector_option(options.upper, objective_count, np.nan)
    normalization = _normalization_factors(nominal, lower, upper) if supplied is None else supplied
    if np.any(normalization <= 0.0) or not np.all(np.isfinite(normalization)):
        raise ValueError("normalization factors must be positive finite values.")
    paired = np.isfinite(lower) & np.isfinite(upper)
    if np.any(lower[paired] > upper[paired]):
        raise ValueError("lower targets must not exceed upper targets.")
    has_nominal = ~np.isnan(nominal)
    has_lower = ~np.isnan(lower)
    has_upper = ~np.isnan(upper)
    raw = weights * base
    # A zero weight gives the exact term 0.0. Compute the products only in weighted columns, so an
    # overflowing deviation of a zero-weight column cannot give 0 * inf = NaN.
    weighted = weights != 0.0
    nominal_term = np.zeros_like(base)
    lower_term = np.zeros_like(base)
    upper_term = np.zeros_like(base)
    nominal_term[:, weighted] = weights[weighted] * np.abs(base[:, weighted] - nominal[weighted])
    lower_term[:, weighted] = (
        weights[weighted]
        * np.maximum(lower[weighted] - base[:, weighted], 0.0)
        / normalization[weighted]
    )
    upper_term[:, weighted] = (
        weights[weighted]
        * np.maximum(base[:, weighted] - upper[weighted], 0.0)
        / normalization[weighted]
    )
    nominal_term[:, ~has_nominal] = np.nan
    lower_term[:, ~has_lower] = np.nan
    upper_term[:, ~has_upper] = np.nan
    return ObjectiveBaseTerms(
        raw=raw,
        nominal=nominal_term,
        lower=lower_term,
        upper=upper_term,
        has_nominal=has_nominal,
        has_lower=has_lower,
        has_upper=has_upper,
    )


def _normalization_factors(nominal: FloatArray, lower: FloatArray, upper: FloatArray) -> FloatArray:
    """Derive the default divisors; ``ScalarizationOptions.normalization`` states the rule.

    Parameters
    ----------
    nominal, lower, upper : FloatArray
        Expanded targets, shape (n_objectives,). NaN marks a missing target.

    Returns
    -------
    FloatArray
        One finite positive divisor per objective column, shape (n_objectives,).
    """
    result = np.full(nominal.size, np.nan, dtype=np.float64)
    for candidate in (upper - lower, np.abs(upper), np.abs(lower), np.abs(nominal)):
        unsuitable = ~np.isfinite(result) | (result == 0.0)
        result[unsuitable] = candidate[unsuitable]
    unsuitable = ~np.isfinite(result) | (result == 0.0)
    result[unsuitable] = 1.0
    return result


def scalarize_linear(values: FloatArray, options: ScalarizationOptions | None = None) -> FloatArray:
    """Return the sum of the selected terms of each row.

    :class:`ScalarizationOptions` states the term selection.

    Parameters
    ----------
    values : FloatArray
        Finite objective values, shape (n_samples, n_objectives).
    options : ScalarizationOptions | None
        Targets and weights. None uses ``ScalarizationOptions()``.

    Returns
    -------
    FloatArray
        Sum of the selected terms of each row, shape (n_samples,).

    Raises
    ------
    ValueError
        As :func:`objective_base_terms`.
    """

    effective_options = _DEFAULT_SCALARIZATION if options is None else options
    terms = _select_objective_terms(values, effective_options)
    return np.sum(terms, axis=1)


def scalarize_quadratic(
    values: FloatArray, options: ScalarizationOptions | None = None
) -> FloatArray:
    """Return the sum of the squared selected terms of each row.

    Squaring emphasizes large terms. The weight applies before squaring, so a weight w scales a
    squared term by ``w**2``. A negative raw value contributes its square.
    :class:`ScalarizationOptions` states the term selection.

    Parameters
    ----------
    values : FloatArray
        Finite objective values, shape (n_samples, n_objectives).
    options : ScalarizationOptions | None
        Targets and weights. None uses ``ScalarizationOptions()``.

    Returns
    -------
    FloatArray
        Sum of the squared selected terms of each row, shape (n_samples,).

    Raises
    ------
    ValueError
        As :func:`objective_base_terms`.
    """

    effective_options = _DEFAULT_SCALARIZATION if options is None else options
    terms = _select_objective_terms(values, effective_options)
    return np.sum(terms**2, axis=1)


def scalarize_worst_case(
    values: FloatArray, options: ScalarizationOptions | None = None
) -> FloatArray:
    """Return the largest selected term of each row.

    The largest term decides the score; smaller terms cannot offset it. The comparison uses the
    signed terms, not their magnitudes. :class:`ScalarizationOptions` states the term selection.

    Parameters
    ----------
    values : FloatArray
        Finite objective values, shape (n_samples, n_objectives).
    options : ScalarizationOptions | None
        Targets and weights. None uses ``ScalarizationOptions()``.

    Returns
    -------
    FloatArray
        Largest selected term of each row, shape (n_samples,).

    Raises
    ------
    ValueError
        As :func:`objective_base_terms`.
    """

    effective_options = _DEFAULT_SCALARIZATION if options is None else options
    terms = _select_objective_terms(values, effective_options)
    return np.max(terms, axis=1)


def _select_objective_terms(values: FloatArray, options: ScalarizationOptions) -> FloatArray:
    """Return the selected weighted term of each objective column.

    The term-definition masks of :class:`ObjectiveBaseTerms` decide the selection, so a defined
    target selects its term also when that term is not finite. :class:`ScalarizationOptions`
    states the priority.

    Parameters
    ----------
    values : FloatArray
        Finite objective values, shape (n_samples, n_objectives).
    options : ScalarizationOptions
        Targets and weights.

    Returns
    -------
    FloatArray
        Selected terms, shape (n_samples, n_objectives). Violations and deviations are
        nonnegative before weighting, so these terms take the sign of the weight. A raw term is
        the weight times the objective value.
    """
    base_terms = objective_base_terms(values, options)
    # Select per column from the lowest to the highest priority with the masks.
    terms = base_terms.raw.copy()
    has_lower, has_upper = base_terms.has_lower, base_terms.has_upper
    nominal_only = base_terms.has_nominal & ~has_lower & ~has_upper
    terms[:, nominal_only] = base_terms.nominal[:, nominal_only]
    only_lower = has_lower & ~has_upper
    terms[:, only_lower] = base_terms.lower[:, only_lower]
    only_upper = has_upper & ~has_lower
    terms[:, only_upper] = base_terms.upper[:, only_upper]
    both = has_lower & has_upper
    terms[:, both] = base_terms.lower[:, both] + base_terms.upper[:, both]
    return terms


def _vector_option(value: FloatArray | None, size: int, default: float) -> FloatArray:
    """Broadcast a scalar option to ``size`` columns, or check the width of a vector option.

    Parameters
    ----------
    value : FloatArray | None
        Scalar or vector option value, or None.
    size : int
        Number of columns.
    default : float
        Value of every column when ``value`` is None, for example NaN for a missing target.

    Returns
    -------
    FloatArray
        Option vector, shape (size,). The values are not range-checked here.

    Raises
    ------
    ValueError
        A vector option has another number of values.
    """
    if value is None:
        return np.full(size, default, dtype=np.float64)
    array = as_float_array(value, name="option").reshape(-1)
    if array.size == 1:
        return np.full(size, float(array[0]), dtype=np.float64)
    if array.size != size:
        raise ValueError(f"option has {array.size} values, expected {size}.")
    return array


class _Decomposition(NamedTuple):
    """Merit decomposition of one evaluated batch, from which records are built on request.

    A tuple holds the arrays without the copy that a read-only record makes. A caller that needs
    the record of one row, such as a line search, therefore pays only for that row. The fields
    have the meaning and the shapes of the fields of the same name of
    :class:`~designoptpy.point.results.ObjectiveEvaluationBatch`.

    Attributes
    ----------
    points, base_objectives : FloatArray
        Design rows (n_samples, n_variables) and raw objectives (n_samples, n_objectives).
    unconstrained_objective, objective : FloatArray
        Scalarized objectives and merits, shape (n_samples,).
    constraints : ConstraintValues
        Residuals of the batch, one row per design.
    inequality_penalty, equality_penalty, barrier : FloatArray
        Row sums of the term matrices, shape (n_samples,).
    inequality_penalty_terms, equality_penalty_terms, barrier_terms : FloatArray
        Policy value of each residual, before scaling by ``penalty_constant``.
    """

    points: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: FloatArray
    objective: FloatArray
    constraints: ConstraintValues
    inequality_penalty: FloatArray
    equality_penalty: FloatArray
    barrier: FloatArray
    inequality_penalty_terms: FloatArray
    equality_penalty_terms: FloatArray
    barrier_terms: FloatArray

    def record(self, index: int) -> ObjectiveEvaluation:
        """Build the read-only record of one evaluated row.

        Parameters
        ----------
        index : int
            Row index in the batch, ``0 <= index < n_samples``.

        Returns
        -------
        ObjectiveEvaluation
            New record. It stores its own read-only copies of the row arrays.
        """
        return ObjectiveEvaluation(
            point=self.points[index],
            base_objectives=self.base_objectives[index],
            unconstrained_objective=float(self.unconstrained_objective[index]),
            objective=float(self.objective[index]),
            constraints=self.constraints.row(index),
            inequality_penalty=float(self.inequality_penalty[index]),
            equality_penalty=float(self.equality_penalty[index]),
            barrier=float(self.barrier[index]),
            inequality_penalty_terms=self.inequality_penalty_terms[index],
            equality_penalty_terms=self.equality_penalty_terms[index],
            barrier_terms=self.barrier_terms[index],
        )

    def batch(self) -> ObjectiveEvaluationBatch:
        """Build the read-only batch record of the whole decomposition."""
        return ObjectiveEvaluationBatch(**self._asdict())


class ObjectiveEvaluator:
    """Evaluate the merit of design rows and count the callback rows.

    The module docstring defines the merit. The methods differ in what they return:

    - :meth:`values` and :meth:`scalar`: the merits only.
    - :meth:`values_and_constraints`: the merits and the constraint witness of each row.
    - :meth:`evaluate`, :meth:`evaluate_batch`, :meth:`evaluate_deferred`, and
      :meth:`values_constraints_and_records`: the merits and the decomposition records.
    - :meth:`constraints_then_feasible_values` and :meth:`constraints_then_feasible_records`:
      the constraints of every row, then the objective of the feasible rows only.

    The methods that keep records run the penalty and barrier policies also with
    ``penalty_constant=0``, so a policy error can occur there and not in the methods that
    return only values. Every evaluation method raises ValueError when a callback, the
    scalarizer, or a policy returns an output of the wrong shape or domain, or when a merit
    holds NaN or negative infinity.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem whose callbacks the evaluator calls.
    options : EvaluationOptions
        Merit policy.
    objective_evaluations, constraint_evaluations : int
        Objective rows and nonlinear constraint callback rows evaluated so far. Linear
        constraint rows cost no callback row.
    gradient_evaluations, hessian_evaluations, subproblem_evaluations : int
        Counters for the solvers that use this evaluator. The evaluator does not change them.
    """

    def __init__(
        self, problem: OptimizationProblem, options: EvaluationOptions | None = None
    ) -> None:
        """Create an evaluator with zero counters; no callback runs here.

        Parameters
        ----------
        problem : OptimizationProblem
            Validated problem that supplies the objective, the constraints, and the design
            dimension.
        options : EvaluationOptions | None
            Merit policy. None uses ``EvaluationOptions()``.
        """
        self.problem = problem
        self.options = EvaluationOptions() if options is None else options
        self.objective_evaluations = 0
        self.constraint_evaluations = 0
        self.gradient_evaluations = 0
        self.hessian_evaluations = 0
        self.subproblem_evaluations = 0

    def evaluate(self, points: object) -> tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]:
        """Return the merits and one decomposition record per design row.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]
            Merits, shape (n_samples,), and read-only records in the row order of ``points``.
        """

        values, _, decomposition = self._evaluate(points, include_records=True)
        assert decomposition is not None  # include_records=True always gives a decomposition.
        return values, tuple(decomposition.record(index) for index in range(values.shape[0]))

    def evaluate_batch(self, points: object) -> ObjectiveEvaluationBatch:
        """Evaluate like :meth:`evaluate`, but return the decomposition as one batch record.

        The callback calls, the counts, and the policy calls are those of :meth:`evaluate`.
        ``record(i)`` of the result equals record i of :meth:`evaluate`. A zero-row batch still
        calls the callbacks with the zero-row matrix. The arrays then have zero rows and the widths
        of the callback outputs; an empty one-dimensional objective output counts as one column.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        ObjectiveEvaluationBatch
            Read-only arrays with one row per design.
        """
        _, _, decomposition = self._evaluate(points, include_records=True)
        assert decomposition is not None  # include_records=True always gives a decomposition.
        return decomposition.batch()

    def evaluate_deferred(
        self, points: object
    ) -> tuple[FloatArray, Callable[[int], ObjectiveEvaluation]]:
        """Evaluate like :meth:`evaluate`, but build each record only on request.

        The callback and policy calls are those of :meth:`evaluate`, so their errors occur here. A
        caller that keeps the record of one of many rows, such as a line search, saves the
        construction of the other records. The record builder keeps its own copies of the design
        rows and the raw objective values. A later change of the input array or of a reused
        callback output buffer therefore does not change a record.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        values : FloatArray
            Merits, shape (n_samples,), the values of :meth:`evaluate`.
        record : Callable[[int], ObjectiveEvaluation]
            Record builder. ``record(i)`` with ``0 <= i < n_samples`` returns a new read-only record
            of row i, equal to record i of :meth:`evaluate`.
        """
        values, _, decomposition = self._evaluate(points, include_records=True)
        assert decomposition is not None  # include_records=True always gives a decomposition.
        return values, decomposition.record

    def values(self, points: object) -> FloatArray:
        """Return the merits without decomposition records.

        The merits and the counts equal those of :meth:`evaluate`.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray
            Merits, shape (n_samples,), in the row order of ``points``.

        See Also
        --------
        evaluate : Also return the decomposition record of each merit.
        values_and_constraints : Also return the constraint values of the same batch.
        scalar : Evaluate exactly one design and return a Python float.
        """
        values, _, _ = self._evaluate(points, include_records=False)
        return values

    def values_and_constraints(self, points: object) -> tuple[FloatArray, ConstraintValues]:
        """Return the merits and the constraint values of the same callback batch.

        Row i of the constraint values is the constraint witness of design row i. As in
        :meth:`values`, no records are built.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        values : FloatArray
            Merits, shape (n_samples,), the values of :meth:`values`.
        constraints : ConstraintValues
            Linear and nonlinear constraint values, one row per design in row order, with the
            tolerance of each constraint source. A problem without constraints gives zero-column
            groups, which are feasible. ``constraints.row(i)`` selects the witness of row i.
        """
        values, constraints, _ = self._evaluate(points, include_records=False)
        if constraints is None:
            constraints = ConstraintValues.empty(values.shape[0])
        return values, constraints

    def values_constraints_and_records(
        self, points: object
    ) -> tuple[FloatArray, ConstraintValues, Callable[[int], ObjectiveEvaluation]]:
        """Return the merits, the constraint values, and a record builder of one callback batch.

        The callback calls, the merits, and the constraint values equal those of
        :meth:`values_and_constraints`. The penalty and barrier policies also run, also with
        ``penalty_constant=0``, so their errors occur here.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        values : FloatArray
            Merits, shape (n_samples,), the values of :meth:`values_and_constraints`.
        constraints : ConstraintValues
            Constraint values as :meth:`values_and_constraints` returns them.
        record : Callable[[int], ObjectiveEvaluation]
            Record builder of :meth:`evaluate_deferred`.
        """
        values, constraints, decomposition = self._evaluate(points, include_records=True)
        # A record always computes the constraint values, also the zero-column ones.
        assert constraints is not None and decomposition is not None
        return values, constraints, decomposition.record

    def constraints_then_feasible_values(
        self, points: object
    ) -> tuple[FloatArray, ConstraintValues, BoolArray]:
        """Evaluate the constraints of every row, then the objective of the feasible rows only.

        A row is feasible when ``ConstraintValues.violation(None) == 0``: no residual exceeds the
        tolerance of its source. This is the rule of feasible-first selection, which reads the
        objective of an infeasible design only to break an exact tie of the violation. The method
        therefore skips that objective and saves its rows: the objective counter grows by the
        feasible rows only. The objective batch holds only the feasible rows, in batch order, so
        the objective callback must treat its rows independently. The merit of an evaluated row
        equals the merit of :meth:`values_and_constraints`, because the policy must have no
        constraint term.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        values : FloatArray
            Merit of each row, shape (n_samples,). An infeasible row holds positive infinity, which
            here marks an unavailable value, not a barrier rejection.
        constraints : ConstraintValues
            Constraint values of every row, in row order, with the source tolerances.
        evaluated : BoolArray
            True for a row whose objective was evaluated (a feasible row), shape (n_samples,).

        Raises
        ------
        ValueError
            The policy has a constraint term: a positive ``penalty_constant``, or a nonzero
            multiplier or merit weight.
        """
        values, constraints, evaluated, _ = self._constraints_then_feasible(
            points, include_records=False
        )
        return values, constraints, evaluated

    def constraints_then_feasible_records(
        self, points: object
    ) -> tuple[FloatArray, ConstraintValues, BoolArray, Callable[[int], ObjectiveEvaluation]]:
        """Evaluate like :meth:`constraints_then_feasible_values` and also return a record builder.

        The callback calls are those of :meth:`constraints_then_feasible_values`. The decomposition
        of an evaluated row reads the constraint values that this call already observed, so no
        callback runs twice. The penalty and barrier policies of the evaluated rows run, also with
        ``penalty_constant=0``.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).

        Returns
        -------
        values, constraints, evaluated
            As :meth:`constraints_then_feasible_values` returns them. ``record(i).objective`` equals
            ``values[i]``.
        record : Callable[[int], ObjectiveEvaluation]
            Record builder that takes the batch index of an evaluated row. The ``constraints`` of
            the record is that row of ``constraints``. A skipped row has no objective and no record,
            so ``record`` raises ValueError for it.

        Raises
        ------
        ValueError
            As :meth:`constraints_then_feasible_values`.
        """
        values, constraints, evaluated, record = self._constraints_then_feasible(
            points, include_records=True
        )
        assert record is not None  # include_records=True always gives a record builder.
        return values, constraints, evaluated, record

    def _constraints_then_feasible(
        self, points: object, *, include_records: bool
    ) -> tuple[
        FloatArray, ConstraintValues, BoolArray, Callable[[int], ObjectiveEvaluation] | None
    ]:
        """Run the constraints-first evaluation, with or without a record builder.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).
        include_records : bool
            True runs the decomposition of the evaluated rows and returns a record builder.

        Returns
        -------
        values, constraints, evaluated
            As :meth:`constraints_then_feasible_values` returns them.
        record : Callable[[int], ObjectiveEvaluation] | None
            Record builder of :meth:`constraints_then_feasible_records`, or None without records.

        Raises
        ------
        ValueError
            As :meth:`constraints_then_feasible_values`.
        """
        constraint_terms = self.options.penalty_constant > 0.0 or any(
            np.any(np.asarray(getattr(self.options, name)) != 0.0)
            for name in (
                "inequality_lagrange",
                "equality_lagrange",
                "inequality_merit_weight",
                "equality_merit_weight",
            )
        )
        if constraint_terms:
            raise ValueError(
                "constraints_then_feasible_values requires an evaluation policy without "
                "penalty, multiplier, or merit-weight terms."
            )
        samples = as_points(points, dimension=self.problem.bounds.dimension)
        constraints = self.problem._evaluate_validated_constraints(samples)
        if self.problem.constraints is not None:
            self.constraint_evaluations += (
                samples.shape[0] * self.problem.constraints.callback_count
            )
        evaluated = constraints.violation(None) == 0.0
        values = np.full(samples.shape[0], np.inf)
        if not include_records:
            if np.any(evaluated):
                _, values[evaluated] = self._scalarized_objective(samples[evaluated])
            return values, constraints, evaluated, None
        rows = np.flatnonzero(evaluated)
        subset_decomposition: _Decomposition | None = None
        if rows.size:
            base, unconstrained = self._scalarized_objective(samples[rows])
            # The decomposition of the evaluated rows reads the constraint rows of this call.
            subset = ConstraintValues(
                constraints.inequality[rows],
                constraints.equality[rows],
                inequality_tolerance=constraints.inequality_tolerance,
                equality_tolerance=constraints.equality_tolerance,
            )
            values[rows], subset_decomposition = self._merit(
                samples[rows], base, unconstrained, subset, include_records=True
            )
        position = {int(row): index for index, row in enumerate(rows)}

        def record(index: int) -> ObjectiveEvaluation:
            """Return the record of an evaluated batch row; a skipped row raises ValueError."""
            if subset_decomposition is None or index not in position:
                raise ValueError("a skipped row has no objective and no evaluation record.")
            return subset_decomposition.record(position[index])

        return values, constraints, evaluated, record

    def _scalarized_objective(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Call the objective once, validate its output, and scalarize it.

        The call adds the row count to ``objective_evaluations``.

        Parameters
        ----------
        samples : FloatArray
            Validated design rows, shape (n_samples, n_variables).

        Returns
        -------
        base : FloatArray
            Raw objective matrix, shape (n_samples, n_objectives).
        unconstrained : FloatArray
            Scalarized objective of each row, shape (n_samples,): finite, or positive infinity from
            a penalized objective value.

        Raises
        ------
        ValueError
            The objective output has another shape or a value that is not finite, or the
            scalarizer returns invalid values.
        """
        raw = self.problem.objective(samples)
        penalized = isinstance(raw, PenalizedObjectiveValues)
        base = as_float_array(
            raw.values if isinstance(raw, PenalizedObjectiveValues) else raw, name="objective"
        )
        if base.ndim == 0:
            if samples.shape[0] != 1:
                raise ValueError("objective returned one scalar for multiple samples.")
            base = base.reshape(1, 1)
        elif base.ndim == 1:
            if base.size == samples.shape[0]:
                base = base.reshape(-1, 1)
            elif samples.shape[0] == 1:
                base = base.reshape(1, -1)
            else:
                raise ValueError("objective returned an incompatible vector.")
        if base.ndim != 2 or base.shape[0] != samples.shape[0]:
            raise ValueError("objective must return one row per sample.")
        if samples.shape[0] and base.shape[1] == 0:
            raise ValueError("objective must contain at least one column.")
        if not penalized and not np.all(np.isfinite(base)):
            raise ValueError("objective returned non-finite values.")
        self.objective_evaluations += samples.shape[0]
        if base.shape[1] == 1:
            unconstrained = base[:, 0].copy()
        elif self.options.scalarizer is None:
            # Default ScalarizationOptions select the unit-weight raw term of every column, so
            # scalarize_linear(base) is the row sum. The sum runs over a C-ordered array, as in
            # scalarize_linear, so the rounding is the same. A penalized infinite value stays an
            # error there and here.
            if not np.all(np.isfinite(base)):
                raise ValueError("values must be a finite sample-major objective matrix.")
            unconstrained = np.sum(np.ascontiguousarray(base), axis=1)
        else:
            unconstrained = as_float_array(
                self.options.scalarizer(base), name="scalarizer"
            ).reshape(-1)
        valid = np.isfinite(unconstrained) | (penalized & np.isposinf(unconstrained))
        if unconstrained.shape != (samples.shape[0],) or not np.all(valid):
            raise ValueError("scalarizer must return one finite scalar per sample.")
        return base, unconstrained

    def _evaluate(
        self, points: object, *, include_records: bool
    ) -> tuple[FloatArray, ConstraintValues | None, _Decomposition | None]:
        """Validate the design rows once and compute the merits, with or without the decomposition.

        The penalty and barrier policies run only for ``penalty_constant > 0`` or with
        ``include_records``. Otherwise their terms are zero, so a disabled policy costs no work and
        cannot stop a solve. Without a constraint source, penalty terms, and records, the merit is
        the scalarized objective and no constraint values are built. The call adds the objective
        rows and the nonlinear constraint callback rows to the counters.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).
        include_records : bool
            True computes the full decomposition, also with ``penalty_constant=0``.

        Returns
        -------
        values : FloatArray
            Merit of each row, shape (n_samples,): finite or positive infinity. Positive infinity
            can come from a barrier, a saturated penalty, a penalized objective value, or the
            overflow of finite terms, so it does not by itself prove a barrier rejection.
        constraints : ConstraintValues | None
            Constraint values of the batch, or None when no constraint values are built.
        decomposition : _Decomposition | None
            Decomposition of the batch with its own copies of the arrays, or None without
            ``include_records``.

        Raises
        ------
        ValueError
            As listed on :class:`ObjectiveEvaluator`.
        """
        samples = as_points(points, dimension=self.problem.bounds.dimension)
        base, unconstrained = self._scalarized_objective(samples)

        # Penalty and barrier terms enter the merit only for a positive penalty_constant. Skip
        # their policy callbacks otherwise, unless records request the full decomposition.
        # A disabled penalty then costs no work and cannot stop a solve.
        penalty_terms = self.options.penalty_constant > 0.0 or include_records
        if not self.problem.has_constraints and not penalty_terms:
            # Without a constraint source every constraint term is zero, so the merit is the
            # scalarized objective. No empty constraint record is needed.
            return unconstrained.copy(), None, None

        # Linear rows come from coefficient arithmetic and add no callback rows. The samples are
        # validated above, so the problem evaluates them without a second validation.
        constraints = self.problem._evaluate_validated_constraints(samples)
        if self.problem.constraints is not None:
            self.constraint_evaluations += (
                samples.shape[0] * self.problem.constraints.callback_count
            )
        objective, decomposition = self._merit(
            samples, base, unconstrained, constraints, include_records=include_records
        )
        return objective, constraints, decomposition

    def _merit(
        self,
        samples: FloatArray,
        base: FloatArray,
        unconstrained: FloatArray,
        constraints: ConstraintValues,
        *,
        include_records: bool,
    ) -> tuple[FloatArray, _Decomposition | None]:
        """Add the constraint terms to the scalarized objectives and build the decomposition.

        The evaluation of all rows and the constraints-first evaluation of the feasible rows share
        this one formula and one decomposition.

        Parameters
        ----------
        samples : FloatArray
            Validated design rows, shape (n_samples, n_variables).
        base : FloatArray
            Raw objective matrix of these rows, shape (n_samples, n_objectives).
        unconstrained : FloatArray
            Scalarized objective of these rows, shape (n_samples,).
        constraints : ConstraintValues
            Constraint values of these rows, one row per design.
        include_records : bool
            True runs the penalty and barrier policies also with ``penalty_constant=0`` and returns
            the decomposition.

        Returns
        -------
        objective : FloatArray
            Merit of each row, shape (n_samples,): finite or positive infinity.
        decomposition : _Decomposition | None
            Decomposition of these rows, or None without ``include_records``.

        Raises
        ------
        ValueError
            A policy returns invalid values, or a merit holds NaN or negative infinity.
        """
        penalty_terms = self.options.penalty_constant > 0.0 or include_records
        # The penalty and barrier terms, one per residual, and their row sums stay zero unless
        # this branch computes them.
        inequality_penalty_values = np.zeros_like(constraints.inequality)
        equality_penalty_values = np.zeros_like(constraints.equality)
        barrier_values = np.zeros_like(constraints.inequality)
        inequality_penalty = equality_penalty = barrier = np.zeros(samples.shape[0])
        if penalty_terms:
            # A saturated +inf penalty or barrier is valid: it ranks the row after every finite
            # merit. NaN, -inf, and wrong shapes remain errors.
            if (
                self.options.inequality_penalty is None
                and self.options.inequality_barrier is not None
            ):
                barrier_values = _policy_values(
                    self.options.inequality_barrier,
                    constraints.inequality,
                    "inequality_barrier",
                    allow_positive_infinity=True,
                )
            else:
                inequality_penalty_values = _policy_values(
                    self.options.inequality_penalty or squared_inequality_penalty,
                    constraints.inequality,
                    "inequality_penalty",
                    allow_positive_infinity=True,
                )
            equality_penalty_values = _policy_values(
                self.options.equality_penalty or squared_equality_penalty,
                constraints.equality,
                "equality_penalty",
                allow_positive_infinity=True,
            )
            with np.errstate(over="ignore"):
                inequality_penalty = np.sum(inequality_penalty_values, axis=1)
                equality_penalty = np.sum(equality_penalty_values, axis=1)
                barrier = np.sum(barrier_values, axis=1)
        objective = unconstrained.copy()
        if constraints.inequality.shape[1]:
            objective += np.sum(
                np.asarray(self.options.inequality_lagrange) * constraints.inequality, axis=1
            )
            objective += np.sum(
                np.asarray(self.options.inequality_merit_weight)
                * np.maximum(constraints.inequality, 0.0),
                axis=1,
            )
        if constraints.equality.shape[1]:
            objective += np.sum(
                np.asarray(self.options.equality_lagrange) * constraints.equality, axis=1
            )
            objective += np.sum(
                np.asarray(self.options.equality_merit_weight) * np.abs(constraints.equality),
                axis=1,
            )
        if self.options.penalty_constant > 0.0:
            # Overflow of finite penalty terms saturates to +inf without a warning.
            with np.errstate(over="ignore"):
                objective += self.options.penalty_constant * barrier
                objective += (inequality_penalty + equality_penalty) / self.options.penalty_constant
        if np.any(np.isnan(objective)) or np.any(np.isneginf(objective)):
            raise ValueError("merit must contain finite values or positive infinity.")

        if not include_records:
            return objective, None

        # The decomposition can serve records after later callback calls, so it keeps its own
        # copies of the design rows, the raw objectives, and the policy terms, which can alias a
        # reused callback buffer. The other arrays are new arrays of this call, and constraints
        # is a read-only record.
        decomposition = _Decomposition(
            points=samples.copy(),
            base_objectives=base.copy(),
            unconstrained_objective=unconstrained.copy(),
            objective=objective.copy(),
            constraints=constraints,
            inequality_penalty=inequality_penalty,
            equality_penalty=equality_penalty,
            barrier=barrier,
            inequality_penalty_terms=inequality_penalty_values.copy(),
            equality_penalty_terms=equality_penalty_values.copy(),
            barrier_terms=barrier_values.copy(),
        )
        return objective, decomposition

    def scalar(self, point: object) -> float:
        """Return the merit of exactly one design as a float.

        The evaluation is that of :meth:`values`, without records.

        Parameters
        ----------
        point : object
            One design vector, or design rows with one row.

        Returns
        -------
        float
            Merit of the design.

        Raises
        ------
        ValueError
            ``point`` does not hold exactly one design.
        """

        values, _, _ = self._evaluate(point, include_records=False)
        if values.size != 1:
            raise ValueError("scalar evaluation requires exactly one point.")
        return float(values[0])


def _policy_values(
    policy: PenaltyFunction,
    residuals: FloatArray,
    name: str,
    *,
    allow_positive_infinity: bool = False,
) -> FloatArray:
    """Call a penalty or barrier policy and validate its output.

    Parameters
    ----------
    policy : PenaltyFunction
        Element-wise penalty or barrier.
    residuals : FloatArray
        Residual matrix, shape (n_samples, n_constraints).
    name : str
        Option name for the error message.
    allow_positive_infinity : bool
        True accepts positive infinity, the saturated value of a penalty or a barrier.

    Returns
    -------
    FloatArray
        Policy values, shape (n_samples, n_constraints).

    Raises
    ------
    ValueError
        The values have another shape, contain NaN or negative infinity, or contain positive
        infinity that is not allowed.
    """
    values = as_float_array(policy(residuals), name=name)
    valid = np.isfinite(values) | (allow_positive_infinity & np.isposinf(values))
    if values.shape != residuals.shape or not np.all(valid):
        raise ValueError(f"{name} must return valid values with the residual shape.")
    return values
