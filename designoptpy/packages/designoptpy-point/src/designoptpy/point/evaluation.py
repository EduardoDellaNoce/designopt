# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate objective and constraint callbacks and return scalar merit values with optional records.

Scalarization reduces multiple objective columns to one value for each design row.
Configured penalties, barriers, and multiplier terms then modify that scalar value.

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Evaluate a one- or two-output constraint callback exactly once.

    The function invokes the supplied function once for the normalized design matrix. A supplied
    function invoked by this evaluator is a callback.
    It keeps inequality and equality groups separate because they use different feasibility
    conditions.

    A single returned array is interpreted as inequality residuals.  A
    two-item tuple is interpreted as inequality and equality residuals.  The
    arrays are normalized to matrices with one sample per row and the final flag reports
    whether the callback used the single-output form.

    Parameters
    ----------
    constraint_function : Callable[..., object]
        Constraint callback returning inequality and equality values.
    design_sample : object
        One design vector or design matrix with one sample per row passed to the
        constraint callback after normalization to two dimensions.
    *args : object
        Additional positional arguments forwarded unchanged to the constraint
        callback after the normalized design matrix.
    **kwargs : object
        Additional keyword arguments forwarded to the wrapped callback.

    Returns
    -------
    tuple[FloatArray, FloatArray, bool]
        Inequality and equality matrices, each with ``n_samples`` rows,
        followed by ``True`` when the callback used the inequality-only form.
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
    """Weights and target values for reducing vector objectives.

    The record configures weights, normalization divisors, nominal targets, and lower and upper
    objective targets. These output targets determine scalarization terms; they do not constrain
    design coordinates. Expanding one supplied weight across all objective columns is scalar
    broadcasting.

    Attributes
    ----------
    weights : FloatArray | None
        Per-objective weights applied to each term; broadcasts a scalar or
        defaults to one when omitted. Weights must be finite.
    normalization : FloatArray | None
        Positive finite per-objective divisors used to scale lower/upper violation terms;
        derived from target width and target magnitudes when omitted.
        Only lower/upper violation terms use these divisors.
    nominal : FloatArray | None
        Per-objective target values for absolute deviation. NaN omits the nominal term.
        A supplied non-NaN limit term takes priority over nominal deviation.
    lower : FloatArray | None
        Per-objective lower targets. NaN omits a lower-limit term.
        -infinity gives zero lower violation but retains limit-term selection.
    upper : FloatArray | None
        Per-objective upper targets. NaN omits an upper-limit term.
        +infinity gives zero upper violation but retains limit-term selection.
        Every finite paired lower/upper target must be ordered.

    Notes
    -----
    The evaluator selects one term per objective column before linear, quadratic, or worst-case
    aggregation. If either limit is non-NaN, it selects its weighted violation, and it adds both
    violations when both limits exist. Otherwise, it selects weighted absolute nominal deviation
    when the nominal value is non-NaN. If no target term exists, it selects the weighted raw
    objective. This selection does not add all four term families.

    For an omitted divisor, the evaluator tries upper minus lower, absolute upper, absolute
    lower, then absolute nominal. It uses the first positive finite value in that order. If none
    exists, it uses one. For objective 3, nominal 2, lower 1, and upper 5, the selected limit
    violation is zero. The nominal deviation of one is not selected. All values assume unit weight.
    """

    weights: FloatArray | None = None
    normalization: FloatArray | None = None
    nominal: FloatArray | None = None
    lower: FloatArray | None = None
    upper: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate scalarization vectors and preserve documented inactive-target markers.

        The method requires finite weights, positive divisors, and correctly signed target
        infinities. It checks ordered finite paired targets before evaluation chooses active
        objective terms.

        No explicit inputs. The initialized fields are documented on :class:`ScalarizationOptions`.

        Returns
        -------
        None
            The method validates and initializes this ScalarizationOptions instance in place. It
            returns no value.
        """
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
    """Policies for converting raw objective and constraint values to a merit value.

    The record configures the scalar objective transformation and constraint merit terms.
    A merit value combines optimization preference and constraint treatment in one scalar for each
    design row.

    Attributes
    ----------
    scalarizer : Scalarizer | None
        Custom function reducing a multi-objective matrix to a scalar merit
        per sample, used in place of the default linear-weighted sum when
        the objective returns more than one column.
    penalty_constant : float
        Nonnegative factor ``c``. For ``c > 0``, merit adds ``c * barrier``
        and ``(inequality_penalty + equality_penalty) / c``. Thus increasing
        ``c`` strengthens barriers and weakens penalties. Zero disables both,
        while Lagrange and merit-weight terms still apply. Default is zero.
        With ``c == 0``, value-only evaluations do not call the penalty and barrier
        policies; evaluations that retain records still call them for the decomposition.
    inequality_penalty : PenaltyFunction | None
        Custom penalty applied to inequality residuals, replacing the default squared-violation
        penalty. The function receives residuals with shape (n_samples, n_constraints). It
        returns finite values or positive infinity with the same shape. Positive infinity is a
        saturated penalty: the
        merit becomes positive infinity, worse than every finite merit. The evaluator sums
        returned constraint columns for each design row.
    equality_penalty : PenaltyFunction | None
        Custom penalty applied to equality residuals, replacing the default squared-residual
        penalty. The function receives residuals with shape (n_samples, n_constraints). It
        returns finite values or positive infinity with the same shape, as for
        ``inequality_penalty``. The evaluator sums
        returned constraint columns for each design row.
    inequality_barrier : PenaltyFunction | None
        Custom interior-point barrier applied to inequality residuals instead
        of a penalty, active only when ``inequality_penalty`` is unset.
        The function receives residuals with shape (n_samples, n_constraints).
        It returns values with the same shape.
        It returns finite values, or positive infinity to reject a row when penalty_constant is
        positive.
        The evaluator sums returned constraint columns for each design row.
    inequality_lagrange : FloatArray | float
        Per-constraint (or scalar) Lagrange multiplier added linearly to the
        merit for each inequality residual.
    equality_lagrange : FloatArray | float
        Per-constraint (or scalar) Lagrange multiplier added linearly to the
        merit for each equality residual.
    inequality_merit_weight : FloatArray | float
        Per-constraint (or scalar) weight applied to the positive part of
        each inequality residual in an augmented-Lagrangian merit term. Values must be finite
        and nonnegative.
    equality_merit_weight : FloatArray | float
        Per-constraint (or scalar) weight applied to the absolute value of
        each equality residual in an augmented-Lagrangian merit term. Values must be finite
        and nonnegative.

    Raises
    ------
    ValueError
        If ``penalty_constant`` is negative or not finite, a Lagrange multiplier is not
        finite, or a merit weight is negative or not finite.
    TypeError
        If a supplied scalarizer, penalty, or barrier is not callable.

    Notes
    -----
    The merit is the scalar base objective plus ``sum(lambda_i * g)`` and
    ``sum(lambda_e * h)``, plus ``sum(w_i * max(g, 0))`` and
    ``sum(w_e * abs(h))``, and the penalty/barrier terms described above.
    A merit-weight term exists to penalize violation, so its weights must be nonnegative. A
    negative weight would reward a larger violation and make the merit unbounded below along
    infeasible directions. Lagrange multipliers keep both signs, because a multiplier estimate
    can have either sign at a stationary point.
    The scalarizer applies only when the objective has more than one column;
    a single objective column passes through unchanged. Target limits belong
    to :class:`ScalarizationOptions` and describe output targets, not design bounds.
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
        """Validate scalarization callbacks and finite scalar or vector merit coefficients.

        The method requires a nonnegative penalty constant, callable custom terms, and
        nonnegative merit weights.
        Policy validation keeps malformed coefficients out of row-wise merit arithmetic.

        No explicit inputs. The initialized fields are documented on :class:`EvaluationOptions`.

        Returns
        -------
        None
            The method validates and initializes this EvaluationOptions instance in place. It
            returns no value.
        """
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
    """Element-wise quadratic penalty for positive inequality residuals.

    The function returns the squared positive part of each inequality residual.
    Nonpositive residuals satisfy the constraint and contribute zero.

    Parameters
    ----------
    values : FloatArray
        Inequality residuals; positive entries violate the constraints.

    Returns
    -------
    FloatArray
        Element-wise squared positive part, with the same shape as ``values``;
        nonpositive residuals map to zero. A residual above about 1.3e154 overflows to
        positive infinity without a warning. This saturated penalty keeps the correct order: the
        row is worse than every row with a finite penalty.
    """

    with np.errstate(over="ignore"):
        return np.maximum(as_float_array(values, name="values"), 0.0) ** 2


def squared_equality_penalty(values: FloatArray) -> FloatArray:
    """Element-wise quadratic penalty for equality residuals.

    The function squares each equality residual while retaining its shape.
    Squaring penalizes departures from zero with either sign.

    Parameters
    ----------
    values : FloatArray
        Real equality residuals of any shape, squared element by element.

    Returns
    -------
    FloatArray
        Nonnegative squared residuals with the same shape as ``values``. A residual above about
        1.3e154 in magnitude overflows to positive infinity without a warning. This saturated
        penalty keeps the correct order: the row is worse than every row with a finite penalty.
    """

    with np.errstate(over="ignore"):
        return as_float_array(values, name="values") ** 2


def logarithmic_barrier(values: FloatArray) -> FloatArray:
    """Element-wise logarithmic barrier, infinite outside strict feasibility.

    The function returns -log(-values) for negative inequality residuals and positive infinity
    otherwise.
    The barrier excludes the constraint boundary and infeasible points from a finite interior
    objective.

    Parameters
    ----------
    values : FloatArray
        Inequality residuals, where strictly negative entries are feasible.

    Returns
    -------
    FloatArray
        Element-wise ``-log(-values)`` for strictly negative residuals and
        ``inf`` for zero or positive residuals, preserving the input shape.
    """

    values = as_float_array(values, name="values")
    result = np.full(values.shape, np.inf, dtype=np.float64)
    feasible = values < 0.0
    result[feasible] = -np.log(-values[feasible])
    return result


def inverse_barrier(values: FloatArray) -> FloatArray:
    """Element-wise inverse barrier, infinite outside strict feasibility.

    The function returns -1 / values for negative inequality residuals and positive infinity
    otherwise.
    The barrier grows near the constraint boundary and requires strict interior feasibility.

    Parameters
    ----------
    values : FloatArray
        Inequality residuals, where strictly negative entries are feasible.

    Returns
    -------
    FloatArray
        Element-wise ``-1 / values`` for strictly negative residuals and
        ``inf`` for zero or positive residuals, preserving the input shape.
    """

    values = as_float_array(values, name="values")
    result = np.full(values.shape, np.inf, dtype=np.float64)
    feasible = values < 0.0
    result[feasible] = -1.0 / values[feasible]
    return result


def objective_base_terms(
    values: FloatArray, options: ScalarizationOptions | None = None
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return weighted raw, nominal, lower, and upper objective terms.

    The function returns four weighted matrices for raw values, nominal deviations, and lower
    and upper target violations. Target violations use positive parts divided by positive
    normalization factors.

    Parameters
    ----------
    values : FloatArray
        Objective values with samples in rows and objectives in columns. A
        one-dimensional input is treated as one objective.
    options : ScalarizationOptions | None
        Per-output weights, normalization divisors, nominal values, and lower/upper targets.
        :class:`ScalarizationOptions` defaults are used when omitted.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Weighted raw, nominal-deviation, lower-violation, and upper-violation
        matrices, in that order. Each has shape ``(n_samples, n_objectives)``;
        omitted or NaN targets produce NaN entries in the corresponding term.
        Outward infinite limits produce zero violations, rather than omitted terms.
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
    raw = weights * base
    nominal_term = weights * np.abs(base - nominal)
    lower_term = weights * np.maximum(lower - base, 0.0) / normalization
    upper_term = weights * np.maximum(base - upper, 0.0) / normalization
    lower_term[:, np.isnan(lower)] = np.nan
    upper_term[:, np.isnan(upper)] = np.nan
    return raw, nominal_term, lower_term, upper_term


def _normalization_factors(nominal: FloatArray, lower: FloatArray, upper: FloatArray) -> FloatArray:
    """Derive safe per-objective divisors from the target widths and magnitudes.

    :func:`objective_base_terms` calls this function when no normalization divisors are
    supplied. The function replaces unusable derived divisors with 1 so normalization does not
    divide by zero or a NaN or infinite value.

    A derived divisor is the first finite nonzero value of ``upper - lower``, ``abs(upper)``,
    ``abs(lower)``, and ``abs(nominal)``, in that order. A missing target is NaN and therefore
    skipped.

    Parameters
    ----------
    nominal, lower, upper : FloatArray
        Expanded nominal, lower, and upper targets, one per objective column, shape
        (n_objectives,). NaN marks a missing target.

    Returns
    -------
    FloatArray
        One finite nonzero divisor per objective column, shape (n_objectives,).
    """
    result = np.full(nominal.size, np.nan, dtype=np.float64)
    for candidate in (upper - lower, np.abs(upper), np.abs(lower), np.abs(nominal)):
        unsuitable = ~np.isfinite(result) | (result == 0.0)
        result[unsuitable] = candidate[unsuitable]
    unsuitable = ~np.isfinite(result) | (result == 0.0)
    result[unsuitable] = 1.0
    return result


def scalarize_linear(values: FloatArray, options: ScalarizationOptions | None = None) -> FloatArray:
    """Reduce objectives through a weighted linear sum of applicable terms.

    The function sums the selected weighted objective terms for each design row.
    Linear aggregation adds the influence of each selected objective column.

    Parameters
    ----------
    values : FloatArray
        Objective values with samples in rows and objectives in columns.
    options : ScalarizationOptions | None
        Per-output weights, normalization divisors, nominal values, and target limits;
        :class:`ScalarizationOptions` defaults are used when omitted.

    Returns
    -------
    FloatArray
        Weighted sum of selected objective terms for each sample, shape
        ``(n_samples,)``.

    Notes
    -----
    A non-NaN limit term replaces nominal deviation and the raw objective in its column. With
    both limits, the function adds their weighted violations before summing columns. Without
    limit terms, it uses weighted nominal deviation when available, otherwise the weighted raw
    value. This priority measures
    target satisfaction when limits exist. It does not also minimize the raw value. See
    ScalarizationOptions for derived divisors and NaN versus outward-infinity markers.
    """

    effective_options = _DEFAULT_SCALARIZATION if options is None else options
    terms = _select_objective_terms(values, effective_options)
    return np.sum(terms, axis=1)


def scalarize_quadratic(
    values: FloatArray, options: ScalarizationOptions | None = None
) -> FloatArray:
    """Reduce objectives through a weighted quadratic aggregation.

    The function sums the squares of the selected weighted objective terms for each design row.
    Squaring increases the contribution of larger term magnitudes.

    Parameters
    ----------
    values : FloatArray
        Objective values with samples in rows and objectives in columns.
    options : ScalarizationOptions | None
        Per-output weights, normalization divisors, nominal values, and target limits;
        :class:`ScalarizationOptions` defaults are used when omitted.

    Returns
    -------
    FloatArray
        Sum of squared selected objective terms for each sample, shape
        ``(n_samples,)``.

    Notes
    -----
    The function selects limit violation before nominal deviation before the raw value,
    independently for each column. Paired limit violations are added before squaring. Weights are
    applied before squaring. Therefore, a weight w contributes a factor w**2 to the squared selected
    term. This score emphasizes larger selected magnitudes; raw objectives can be negative before
    squaring. See ScalarizationOptions for limit selection, derived divisors, and inactive markers.
    """

    effective_options = _DEFAULT_SCALARIZATION if options is None else options
    terms = _select_objective_terms(values, effective_options)
    return np.sum(terms**2, axis=1)


def scalarize_worst_case(
    values: FloatArray, options: ScalarizationOptions | None = None
) -> FloatArray:
    """Reduce objectives to the greatest applicable weighted term.

    The function returns the largest selected weighted objective term for each design row.
    The largest term controls the score instead of being offset by smaller terms.

    Parameters
    ----------
    values : FloatArray
        Objective values with samples in rows and objectives in columns.
    options : ScalarizationOptions | None
        Per-output weights, normalization divisors, nominal values, and target limits;
        :class:`ScalarizationOptions` defaults are used when omitted.

    Returns
    -------
    FloatArray
        Greatest selected objective term for each sample, shape
        ``(n_samples,)``.

    Notes
    -----
    The function selects limit violation before nominal deviation before the raw value,
    independently for each column. Paired limit violations are added before comparing columns. The
    maximum compares signed weighted terms, not their absolute magnitudes. See ScalarizationOptions
    for limit selection, derived divisors, and inactive markers.
    """

    effective_options = _DEFAULT_SCALARIZATION if options is None else options
    terms = _select_objective_terms(values, effective_options)
    return np.max(terms, axis=1)


def _select_objective_terms(values: FloatArray, options: ScalarizationOptions) -> FloatArray:
    """Select objective columns and apply configured normalization and weights.

    The function prefers target violation terms when target limits exist, then nominal
    deviations, then raw objectives. This priority supplies one applicable term per objective
    column.

    With both limits, the term is the sum of the lower and upper violations. With one limit, it
    is that violation. A limit term replaces the raw value, so a column with limits measures
    target satisfaction only.

    Parameters
    ----------
    values : FloatArray
        Finite objective values, shape (n_samples, n_objectives).
    options : ScalarizationOptions
        Weights, normalization divisors, nominal values, and target limits.

    Returns
    -------
    FloatArray
        Weighted selected term per entry, shape (n_samples, n_objectives). Each term is the
        column weight times the unweighted term. Unweighted violations and nominal deviations are
        nonnegative, so these terms take the sign of the weight. A raw term is the weight times
        the objective value. Weights are finite but may be negative.
    """
    raw, nominal, lower, upper = objective_base_terms(values, options)
    both = lower + upper
    terms = raw.copy()
    has_nominal = ~np.isnan(nominal)
    terms[has_nominal] = nominal[has_nominal]
    has_both = ~np.isnan(both)
    terms[has_both] = both[has_both]
    only_lower = np.isnan(upper) & ~np.isnan(lower)
    only_upper = np.isnan(lower) & ~np.isnan(upper)
    terms[only_lower] = lower[only_lower]
    terms[only_upper] = upper[only_upper]
    return terms


def _vector_option(value: FloatArray | None, size: int, default: float) -> FloatArray:
    """Broadcast a scalar option or validate a vector with the requested width.

    The function broadcasts a scalar to the requested width or accepts a vector with that width.
    Consistent widths align weights and targets with objective or constraint columns.

    Parameters
    ----------
    value : FloatArray | None
        Scalar or vector option value, or None.
    size : int
        Number of columns.
    default : float
        Value for every column when ``value`` is None, for example NaN for a missing target.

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
    """Merit decomposition of one evaluated batch, kept to build records on request.

    :meth:`ObjectiveEvaluator._evaluate` computes it once per batch. Every record route of the
    evaluator builds from it: :meth:`record` gives the :class:`ObjectiveEvaluation` of one row,
    and :meth:`batch` gives the :class:`ObjectiveEvaluationBatch`. A tuple holds the arrays
    without the copy of a read-only record, so a caller that needs one row, such as a line
    search, pays only for that row. The fields have the meaning and shapes of the
    ``ObjectiveEvaluationBatch`` fields of the same name.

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
        Policy values, one per residual, before scaling by ``penalty_constant``.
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
        """Build the read-only decomposition record of one evaluated row.

        Parameters
        ----------
        index : int
            Row index in the evaluated batch, ``0 <= index < n_samples``.

        Returns
        -------
        ObjectiveEvaluation
            New record of the row. It stores independent read-only snapshots of its arrays, so
            the row views need no copy here.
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
        """Build the read-only batch record of the whole decomposition.

        Returns
        -------
        ObjectiveEvaluationBatch
            Record with the arrays of this decomposition, stored as read-only copies.
        """
        return ObjectiveEvaluationBatch(**self._asdict())


class ObjectiveEvaluator:
    """Evaluate a problem consistently while recording evaluation counts.

    The evaluator evaluates raw objectives, scalarizes multiple columns, and adds configured
    constraint terms. It optionally retains read-only records that explain the final merit value
    for each sample.
    Raw callback outputs must be finite. PenalizedObjectiveValues explicitly preserves positive
    infinity from validated barrier rejection across a nested evaluator.
    """

    def __init__(
        self, problem: OptimizationProblem, options: EvaluationOptions | None = None
    ) -> None:
        """Initialize merit evaluation and independent work counters.

        Parameters
        ----------
        problem : OptimizationProblem
            Validated problem providing the objective, constraints, and design dimension.
        options : EvaluationOptions | None
            Merit and retention policy. None creates the default evaluation policy.

        Returns
        -------
        None
            The constructor initializes the evaluator and zeroes all work counters. It does not
            evaluate any callback.
        """
        self.problem = problem
        self.options = EvaluationOptions() if options is None else options
        self.objective_evaluations = 0
        self.constraint_evaluations = 0
        self.gradient_evaluations = 0
        self.hessian_evaluations = 0
        self.subproblem_evaluations = 0

    def evaluate(self, points: object) -> tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]:
        """Evaluate one or more points and return scalar merits and records.

        The method returns scalar merit values and one decomposition record per design row.
        The records preserve raw objectives and constraint terms so callers can explain each scalar
        result.

        Parameters
        ----------
        points : object
            Design points with one sample per row to evaluate.

        Returns
        -------
        tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]
            Scalar merit vector with shape ``(n_samples,)`` and read-only
            per-sample records in the same order as the input rows.
        """

        values, _, decomposition = self._evaluate(points, include_records=True)
        assert decomposition is not None  # include_records=True always gives a decomposition.
        return values, tuple(decomposition.record(index) for index in range(values.shape[0]))

    def evaluate_batch(self, points: object) -> ObjectiveEvaluationBatch:
        """Evaluate designs like :meth:`evaluate` and return the decomposition as arrays.

        The method makes the same callback calls, adds the same counts, and runs the same
        penalty and barrier policies as :meth:`evaluate`. Instead of one record per design, it
        returns one :class:`ObjectiveEvaluationBatch` whose arrays hold one row per design. Its
        ``record(i)`` equals record ``i`` of :meth:`evaluate` for the same batch.

        A zero-row batch, shape (0, n_variables), calls the callbacks with the zero-row matrix,
        as :meth:`evaluate` does. The returned arrays then have zero rows and the widths of
        those callback outputs; a one-dimensional empty objective output is one column.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.

        Returns
        -------
        ObjectiveEvaluationBatch
            Read-only batch record: design rows, raw and scalarized objectives, merits,
            constraint values, penalty and barrier totals, and the per-residual penalty and
            barrier terms before scaling by ``penalty_constant``.

        Raises
        ------
        ValueError
            Callback shapes, scalarization outputs, policy outputs, or raw numerical values are
            invalid.
        """
        _, _, decomposition = self._evaluate(points, include_records=True)
        assert decomposition is not None  # include_records=True always gives a decomposition.
        return decomposition.batch()

    def evaluate_deferred(
        self, points: object
    ) -> tuple[FloatArray, Callable[[int], ObjectiveEvaluation]]:
        """Evaluate designs like :meth:`evaluate`, but build each record only on request.

        The method makes the same callback calls as :meth:`evaluate`, and it runs the penalty
        and barrier policies of the decomposition, so their errors surface here. It returns the
        same scalar merits and a record builder. The record builder is a function that takes a
        row index and returns the :class:`ObjectiveEvaluation` of that row, equal to the record
        that :meth:`evaluate` returns. A caller that keeps the record of only one of many
        evaluated designs, such as a line search, saves the construction of the other records.

        The builder keeps its own copies of the design rows and the raw objective values, so a
        later change of the input array or of a reused callback output buffer does not change
        a record.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.

        Returns
        -------
        values : FloatArray
            Scalar merits with shape (n_samples,), the same values as :meth:`evaluate`.
        record : Callable[[int], ObjectiveEvaluation]
            Record builder. ``record(i)`` takes a row index ``0 <= i < n_samples`` and returns a
            new read-only record of row i.

        Raises
        ------
        ValueError
            Callback shapes, scalarization outputs, policy outputs, or raw numerical values are
            invalid.
        """
        values, _, decomposition = self._evaluate(points, include_records=True)
        assert decomposition is not None  # include_records=True always gives a decomposition.
        return values, decomposition.record

    def values(self, points: object) -> FloatArray:
        """Evaluate one or more designs without allocating decomposition records.

        The method returns the same scalar merit values as evaluate, with the same callback
        counts. It validates and scalarizes each row through the shared evaluation policy.
        It omits only the per-row records and their copied arrays.
        Positive infinity remains available for explicitly marked barrier rejection.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.

        Returns
        -------
        FloatArray
            Scalar merits with shape (n_samples,), in the supplied design-row order.

        Raises
        ------
        ValueError
            Callback shapes, scalarization outputs, or raw numerical values are invalid.

        See Also
        --------
        evaluate : Retain the decomposition of each scalar merit.
        values_and_constraints : Also return the constraint values of the same batch.
        scalar : Evaluate exactly one design and return a Python float.
        """
        values, _, _ = self._evaluate(points, include_records=False)
        return values

    def values_and_constraints(self, points: object) -> tuple[FloatArray, ConstraintValues]:
        """Evaluate designs and return their merits with the constraint values of the same batch.

        The method returns the same scalar merits and callback counts as :meth:`values`. It also
        returns the linear and nonlinear constraint values that this same callback batch
        observed. Row i of these values is the constraint witness of design row i, that is, the
        constraint values observed together with that design. A method that
        keeps the witness with an accepted design can later qualify that exact observation
        without another constraint call. A fresh call can disagree with the accepted observation
        when a constraint callback is noisy or stateful. Like :meth:`values`, this method builds
        no decomposition records, so a disabled penalty or barrier policy still does not run.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.

        Returns
        -------
        values : FloatArray
            Scalar merits with shape (n_samples,), the same values as :meth:`values`.
        constraints : ConstraintValues
            Constraint values with one row per design, in the supplied row order. Each column
            keeps the tolerance of its constraint source. A problem without constraints gives
            zero-column groups, which are feasible. ``ConstraintValues.row`` selects the witness
            of one design.

        Raises
        ------
        ValueError
            Callback shapes, scalarization outputs, or raw numerical values are invalid.
        """
        values, constraints, _ = self._evaluate(points, include_records=False)
        if constraints is None:
            constraints = ConstraintValues.empty(values.shape[0])
        return values, constraints

    def constraints_then_feasible_values(
        self, points: object
    ) -> tuple[FloatArray, ConstraintValues, BoolArray]:
        """Evaluate the constraints of every design, then the objective of the feasible designs.

        The method first evaluates the linear and nonlinear constraints of the whole batch. A
        row is feasible when its largest excess beyond the tolerance of each constraint source is
        zero, ``ConstraintValues.violation(None) == 0``, the rule of feasible-first selection.
        The method then sends only the feasible rows, in their batch order, to the objective
        callback. An infeasible row gets positive infinity, which marks an unavailable value
        here, not a barrier rejection. The returned mask distinguishes the two cases.

        The merit of an evaluated row equals the merit of :meth:`values_and_constraints`, because
        the policy has no constraint term: no positive ``penalty_constant``, and zero
        multipliers and merit weights. Feasible-first selection already requires this policy.
        This skip of the objective is valid because feasible-first selection reads the objective
        of an infeasible design only to break an exact excess tie. It requires a
        row-independent objective callback, because the objective batch holds only the
        feasible rows. The objective counter grows by the feasible rows only.

        Parameters
        ----------
        points : object
            Design points with one sample per row, or one design vector.

        Returns
        -------
        values : FloatArray
            Merit per row, shape (n_samples,): the merit at a feasible row, and positive infinity
            (unavailable) at an infeasible row.
        constraints : ConstraintValues
            Constraint values of every row, in the supplied row order, with source tolerances.
        evaluated : BoolArray
            True for a row whose objective was evaluated, that is, a feasible row, shape
            (n_samples,).

        Raises
        ------
        ValueError
            The evaluation policy has a constraint term, or the callbacks, the scalarizer, or the
            raw values are invalid.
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
        if np.any(evaluated):
            _, values[evaluated] = self._scalarized_objective(samples[evaluated])
        return values, constraints, evaluated

    def _scalarized_objective(self, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate the objective callback once and scalarize its columns.

        The method validates the objective output, adds the row count to
        ``objective_evaluations``, and reduces several objective columns to one scalar per row
        with the scalarizer of the policy, or with the row sum by default.

        Parameters
        ----------
        samples : FloatArray
            Validated design rows, shape (n_samples, n_variables).

        Returns
        -------
        base : FloatArray
            Raw objective matrix, shape (n_samples, n_objectives).
        unconstrained : FloatArray
            Scalarized objective per row, shape (n_samples,): finite, or positive infinity from
            a penalized objective value.

        Raises
        ------
        ValueError
            The objective output has another shape or a non-finite raw value, or the scalarizer
            returns invalid values.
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
        """Share merit validation while building records only for retained evaluations.

        The method validates callback output groups and applies the same scalar merit formula
        with or without retained records. Skipping record allocation reduces storage without
        changing merit values. With records, the method computes the full decomposition now,
        with the penalty and barrier term of each residual, and returns it. Its ``record``
        method builds the record of one row when the caller asks for it, and its ``batch``
        method builds the batch record. Every record route therefore shares this one
        decomposition.

        The merit of one row is the sum of these terms. The first is the scalarized objective. The
        second is the Lagrange terms ``lambda @ c + mu @ h``. The third is the merit-weight terms
        ``w @ max(c, 0) + v @ abs(h)``. When ``penalty_constant`` r is positive, the fourth is ``r *
        barrier + (inequality_penalty + equality_penalty) / r``. Here c are inequality residuals and
        h equality residuals. Each call adds the row count to ``objective_evaluations`` and, for
        nonlinear constraint callbacks, the callback rows to ``constraint_evaluations``. The penalty
        and barrier policies run only when r is positive or records are requested; otherwise their
        terms are zero. Penalty and barrier values may be positive infinity, and finite terms that
        overflow saturate to positive infinity without a warning. A problem without a constraint
        source has only zero constraint terms. Then, without penalty terms and records, the merit is
        the scalarized objective, and the method builds no constraint record.

        The method validates the design rows once. The constraint sources then evaluate the
        validated rows without a second check; the counted callbacks keep their own checks.

        Parameters
        ----------
        points : object
            One design vector or design rows, shape (n_samples, n_variables).
        include_records : bool
            True computes the full decomposition, including the penalty and barrier policies,
            and returns a record builder.

        Returns
        -------
        values : FloatArray
            Merit per row, shape (n_samples,): finite or positive infinity. Positive infinity
            comes from a barrier, from a saturated penalty, from a penalized objective value, or
            from floating-point overflow of finite terms, so it does not by itself prove barrier
            rejection.
        constraints : ConstraintValues | None
            Linear and nonlinear constraint values of this batch, one row per sample. None for a
            problem without a constraint source when neither penalty terms nor records need
            the zero-column record.
        decomposition : _Decomposition | None
            Full decomposition of the batch: ``decomposition.record(i)`` returns a new read-only
            ``ObjectiveEvaluation`` of row i, and ``decomposition.batch()`` returns the
            ``ObjectiveEvaluationBatch``. It keeps its own copies of the design rows, the raw
            objective values, and the policy terms. None when ``include_records`` is False.

        Raises
        ------
        ValueError
            The objective output has another shape or a non-finite raw value, the scalarizer
            or a policy returns invalid values, or the merit contains NaN or negative infinity.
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
            return objective, constraints, None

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
        return objective, constraints, decomposition

    def scalar(self, point: object) -> float:
        """Evaluate a single point and return its scalar merit.

        The method requires exactly one design and returns its configured scalar merit.
        It reuses the batch evaluation policy without allocating decomposition records.

        Parameters
        ----------
        point : object
            Design point to evaluate.

        Returns
        -------
        float
            Scalar merit of the sole input point, including configured
            scalarization, constraint, penalty, barrier, and multiplier terms.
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
    """Validate elementwise custom merit policies before reducing their output.

    The function requires each custom penalty or barrier to preserve the residual matrix shape.
    The evaluator allows positive infinity for penalty and barrier policies. A barrier is infinite
    at or beyond its boundary. An overflowing penalty saturates to positive infinity, which still
    ranks the row after every finite merit.

    Parameters
    ----------
    policy : PenaltyFunction
        Elementwise penalty or barrier callback.
    residuals : FloatArray
        Residual matrix, shape (n_samples, n_constraints).
    name : str
        Option name used in the error message.
    allow_positive_infinity : bool
        True accepts positive infinity, the saturated value of a barrier or a penalty.

    Returns
    -------
    FloatArray
        Policy values, shape (n_samples, n_constraints): finite, or positive infinity when
        allowed.

    Raises
    ------
    ValueError
        The values have another shape, contain NaN, or contain an infinity that the policy kind
        does not allow.
    """
    values = as_float_array(policy(residuals), name=name)
    valid = np.isfinite(values) | (allow_positive_infinity & np.isposinf(values))
    if values.shape != residuals.shape or not np.all(valid):
        raise ValueError(f"{name} must return valid values with the residual shape.")
    return values
