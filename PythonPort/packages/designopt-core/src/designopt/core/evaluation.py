"""Convert design measures into requirement deficits, labels, and ranking scores.

A non-positive deficit satisfies a requirement. A positive deficit violates it. Normalization
makes measure scales comparable. Weights control the importance of limits and ranking criteria.
``coerce_evaluation`` converts every evaluator result with one contract, which all DesignOpt
packages share.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_output_group,
    as_samples,
    expand_row,
)

type Metadata = object


class RequirementSpace(StrEnum):
    """Define how performance and physical feasibility determine acceptance and usefulness.

    The four spaces correspond to the toolbox's ``Omega0`` through ``Omega3`` conventions. An
    enum is an enumeration: a named set of permitted values. Use :meth:`parse` for named members
    or their case-insensitive string values.
    """

    OMEGA_0 = "Omega0"
    OMEGA_1 = "Omega1"
    OMEGA_2 = "Omega2"
    OMEGA_3 = "Omega3"

    @classmethod
    def parse(cls, value: RequirementSpace | str) -> RequirementSpace:
        """Accept a requirement-space enumeration or a case-insensitive name.

        Parameters
        ----------
        value : RequirementSpace or str
            Enumeration member or one of ``"Omega0"`` through ``"Omega3"``.

        Returns
        -------
        RequirementSpace
            Normalized enumeration member.

        Raises
        ------
        ValueError
            If ``value`` is not a supported requirement-space name.
        """

        if isinstance(value, cls):
            return value
        for member in cls:
            if member.value.casefold() == value.casefold():
                return member
        raise ValueError(f"unknown requirement-space type {value!r}")


@dataclass(frozen=True, slots=True, eq=False)
class DesignEvaluation(ImmutableArrayRecord):
    """Store performance and physical-feasibility deficits with one design per row.

    Parameters
    ----------
    performance_deficit : array_like
        Performance deficits with one sample per row and shape ``(n_samples,
        n_performance_requirements)``.
    physical_feasibility_deficit : array_like
        Physical-feasibility deficits with one sample per row and shape ``(n_samples,
        n_feasibility_requirements)``. Its row count must match ``performance_deficit``.
    metadata : object, optional
        Caller-owned information associated with the evaluation. The record does not inspect
        or copy it. Equality requires the same metadata object, rather than equal copied
        contents.

    Notes
    -----
    Non-positive deficits satisfy their corresponding requirements. Negative infinity may
    represent an unbounded or automatically satisfied requirement. Positive infinity explicitly
    rejects the affected design. NaN is malformed data. Arrays are copied into read-only
    ``float64`` snapshots, including after saving and
    restoring with Python pickle.
    """

    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    metadata: Metadata | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Validate both deficit matrices and store independent, read-only floating-point copies."""
        performance = as_samples(
            self.performance_deficit,
            name="performance_deficit",
            finite=False,
        )
        physical = as_samples(
            self.physical_feasibility_deficit,
            name="physical_feasibility_deficit",
            finite=False,
        )
        if performance.shape[0] != physical.shape[0]:
            raise ValueError("performance and physical deficits must have equal row counts")
        if np.any(np.isnan(performance)) or np.any(np.isnan(physical)):
            raise ValueError("deficits must not contain NaN")
        object.__setattr__(
            self,
            "performance_deficit",
            performance,
        )
        object.__setattr__(
            self,
            "physical_feasibility_deficit",
            physical,
        )
        ImmutableArrayRecord.__post_init__(self)

    @property
    def model_rejected(self) -> BoolArray:
        """Identify explicitly rejected designs independently of ordinary requirement violations.

        Returns
        -------
        numpy.ndarray of bool, shape (n_samples,)
            True when either deficit group contains positive infinity. Finite positive
            deficits violate requirements but do not indicate an unavailable model result.
        """
        return np.any(self.performance_deficit == np.inf, axis=1) | np.any(
            self.physical_feasibility_deficit == np.inf, axis=1
        )


@runtime_checkable
class DesignEvaluator(Protocol):
    """Define the evaluation method and result required from a design evaluator.

    This Python protocol specifies an interface through method names and input/result rules.
    Independent evaluator classes need not inherit from the protocol to provide this method.
    Matching capabilities without a common parent class is structural typing.

    The protocol is runtime-checkable: ``isinstance(value, DesignEvaluator)`` is true when
    ``value`` has an ``evaluate`` attribute. The check does not inspect the call signature or
    the result.
    """

    def evaluate(self, design_sample: FloatArray, /) -> DesignEvaluation:
        """Evaluate a design matrix with one design per row.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Design matrix passed by position rather than with ``design_sample=`` with shape
            ``(n_samples, n_dimensions)``.

        Returns
        -------
        DesignEvaluation
            Performance and physical-feasibility deficits for every row. Consumers convert
            the result with :func:`coerce_evaluation`, so the tuple and object forms that it
            accepts also work.
        """


def coerce_evaluation(value: object, n_sample: int) -> DesignEvaluation:
    """Convert an evaluator result to a :class:`DesignEvaluation` with one row per design.

    An ``evaluate`` method and an evaluator function can return the same three forms:

    - a :class:`DesignEvaluation`, returned unchanged after the row check;
    - a tuple ``(performance_deficit[, physical_feasibility_deficit[, metadata]])`` with one
      to three entries;
    - an object with the attributes ``performance_deficit``,
      ``physical_feasibility_deficit``, and ``metadata``.

    An absent (``None``) deficit group becomes an ``(n_sample, 0)`` matrix: that group has no
    requirements. Every supplied group follows the shape rule of
    :func:`~designopt.core.arrays.as_output_group`. For example, an empty vector, such as
    ``[]``, also becomes ``(n_sample, 0)``.

    Parameters
    ----------
    value : object
        Result of an evaluator function or of an ``evaluate`` method.
    n_sample : int
        Number of designs in the request. Both deficit groups must have this row count.

    Returns
    -------
    DesignEvaluation
        Real deficit matrices without NaN, one row per design, and the returned metadata.
        Signed infinities stay as requirement signals.

    Raises
    ------
    TypeError
        If ``value`` has none of the three forms. This includes a bare array, a measure
        result such as :class:`~designopt.core.mapping.MappingResult`, and an object that
        uses other attribute names.
    ValueError
        If a tuple has another length, or a group has the wrong shape or contains NaN.

    Notes
    -----
    Converting supported result forms to one required type is coercion. A bare array is
    rejected because it does not state which deficit group it holds. A measure array is also
    rejected: raw measures are not deficits, so their satisfaction signs and scores would be
    wrong. An object form must expose all three attribute names of
    :class:`DesignEvaluation`, so a misspelled or renamed attribute raises an error instead of
    being ignored.
    """
    if isinstance(value, DesignEvaluation):
        if value.performance_deficit.shape[0] != n_sample:
            raise ValueError("evaluator returned the wrong number of sample rows")
        return value
    fields = ("performance_deficit", "physical_feasibility_deficit", "metadata")
    if isinstance(value, tuple):
        if not 1 <= len(value) <= 3:
            raise ValueError("an evaluation result tuple must contain one, two, or three values")
        performance = value[0]
        physical = value[1] if len(value) > 1 else None
        metadata = value[2] if len(value) > 2 else None
    elif all(hasattr(value, name) for name in fields):
        performance, physical, metadata = (getattr(value, name) for name in fields)
    else:
        raise TypeError(
            "an evaluator result must be a DesignEvaluation, a (performance_deficit"
            "[, physical_feasibility_deficit[, metadata]]) tuple, or an object with "
            "performance_deficit, physical_feasibility_deficit, and metadata attributes; "
            f"got {type(value).__name__}"
        )
    return DesignEvaluation(
        np.empty((n_sample, 0))
        if performance is None
        else as_output_group(performance, n_sample, name="performance_deficit"),
        np.empty((n_sample, 0))
        if physical is None
        else as_output_group(physical, n_sample, name="physical_feasibility_deficit"),
        metadata,
    )


class ScoreFunction(Protocol):
    """Define a callable interface for scoring satisfying or violating deficit rows.

    A callable is a function or object that Python can call with parentheses. This protocol
    specifies the required arguments and one finite score per row.

    Objects satisfy these calling requirements without inheriting from a common class. This
    capability-based interface uses structural typing, expressed through a Python protocol.
    """

    def __call__(
        self,
        deficits: FloatArray,
        weights: FloatArray,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Calculate one finite ranking score per deficit row.

        Parameters
        ----------
        deficits : numpy.ndarray
            For good rows, signed deficits with NaN for inactive requirements. For bad
            rows, nonnegative violations with zero for inactive or satisfied requirements.
            Explicitly rejected rows never reach a custom scorer.
        weights : numpy.ndarray
            One positive weight per deficit column.
        *args, **kwargs : object
            Extra arguments forwarded by :func:`deficit_to_label_score`. ``*args`` supplies
            positional values; ``**kwargs`` supplies values by keyword name.

        Returns
        -------
        array_like
            One finite scalar score per input row.
        """


type ScoreOptions = Sequence[object] | Mapping[str, object] | None


@dataclass(frozen=True, slots=True, eq=False)
class DeficitConversionPolicy(ImmutableArrayRecord):
    """Store reusable measure-to-deficit settings with independent copies of option values.

    Explicit normalization factors keep later batches on the same reference scale.

    Parameters
    ----------
    lower_limit, upper_limit : array_like, optional
        Scalar or per-measure admissible limits; NaN denotes an absent limit.
    normalization_factor : array_like, optional
        Positive finite divisors, or NaN for automatic limit-based factors.
    weight : array_like, default=1.0
        Positive finite common limit weights. Multiply positive normalized differences by
        these weights. Divide nonpositive normalized differences by these weights.
    weight_lower_limit, weight_upper_limit : array_like or None, optional
        Direction-specific weights overriding ``weight``.
    normalize_with_measure : bool, default=False
        Permit observed statistics in automatic normalization. For comparable batches,
        retain the factors returned from a reference batch and create a policy with those
        explicit factors before converting other batches.

    Notes
    -----
    A positive normalized difference violates a limit. A nonpositive difference satisfies it.
    For difference ``d`` and weight ``w``, use ``w*d`` when ``d > 0`` and ``d/w`` otherwise.
    The larger weighted lower/upper difference determines the deficit.
    Increasing a weight raises violations and moves satisfying margins toward zero.
    Positive weights preserve feasibility signs in exact arithmetic.
    They can change rankings and the controlling limit.
    """

    lower_limit: object = -np.inf
    upper_limit: object = 0.0
    normalization_factor: object = np.nan
    weight: object = 1.0
    weight_lower_limit: object | None = None
    weight_upper_limit: object | None = None
    normalize_with_measure: bool = False

    def __post_init__(self) -> None:
        """Validate option values, then recursively copy supported containers."""
        if not isinstance(self.normalize_with_measure, bool):
            raise TypeError("normalize_with_measure must be boolean")
        lower = as_float_array(self.lower_limit, name="lower_limit")
        upper = as_float_array(self.upper_limit, name="upper_limit")
        if lower.size == upper.size or lower.size == 1 or upper.size == 1:
            lower_values, upper_values = np.broadcast_arrays(lower.reshape(-1), upper.reshape(-1))
            if np.any(
                np.isfinite(lower_values)
                & np.isfinite(upper_values)
                & (lower_values > upper_values)
            ):
                raise ValueError("finite lower limits must not exceed upper limits")
        _validate_normalization_factor(self.normalization_factor)
        for name in ("weight", "weight_lower_limit", "weight_upper_limit"):
            value = getattr(self, name)
            if value is not None:
                _validate_positive_weights(value, name)
        ImmutableArrayRecord.__post_init__(self)

    def convert(self, measure: object) -> tuple[FloatArray, FloatArray]:
        """Convert a measure batch using this policy and return the effective normalization
        factors.

        Parameters
        ----------
        measure : array_like
            Real matrix without NaN, of shape ``(n_samples, n_measures)``. Signed infinities
            retain explicit requirement signals.

        Returns
        -------
        deficit, normalization_factor : numpy.ndarray
            Signed weighted deficits and effective per-column divisors.

        Raises
        ------
        ValueError
            If data or policy values violate :func:`measure_to_deficit`.
        """
        return measure_to_deficit(
            measure,
            self.lower_limit,
            self.upper_limit,
            self.normalization_factor,
            self.weight,
            weight_lower_limit=self.weight_lower_limit,
            weight_upper_limit=self.weight_upper_limit,
            normalize_with_measure=self.normalize_with_measure,
        )


@dataclass(frozen=True, slots=True, eq=False)
class DeficitScoringPolicy(ImmutableArrayRecord):
    """Store reusable ranking settings while deriving satisfaction labels from the deficits.

    Changing a scorer changes ranking. It does not change whether a requirement is satisfied.

    Parameters
    ----------
    deficit_weight : array_like, default=1.0
        Positive finite scalar or per-requirement ranking weights.
    score_good, score_bad : callable, str or None, optional
        Custom scorer or ``"worst-case"``/``"max"``. None retains geometric good scores and
        Euclidean violation scores. Supplied function objects retain their identity.
    score_good_options, score_bad_options : sequence, mapping or None, optional
        Independent copies passed to the matching scorer. A sequence supplies ordered
        positional arguments. A mapping supplies keyword/value pairs.
    """

    deficit_weight: object = 1.0
    score_good: ScoreFunction | str | None = None
    score_bad: ScoreFunction | str | None = None
    score_good_options: ScoreOptions = None
    score_bad_options: ScoreOptions = None

    def __post_init__(self) -> None:
        """Validate scorers and options before storing independent copies of option values."""
        _validate_scoring_configuration(self.score_good, self.score_good_options, "score_good")
        _validate_scoring_configuration(self.score_bad, self.score_bad_options, "score_bad")
        _validate_positive_weights(self.deficit_weight, "deficit_weight")
        ImmutableArrayRecord.__post_init__(self)

    def score(self, measure_deficit: object) -> tuple[BoolArray, FloatArray]:
        """Apply this policy to return satisfaction labels and ranking scores.

        Parameters
        ----------
        measure_deficit : array_like
            Signed deficits with one sample per row; negative infinity marks an inactive
            requirement.

        Returns
        -------
        label, score : numpy.ndarray
            Deficit-derived satisfaction labels and ranking scores. Explicitly rejected
            groups receive a false label and positive-infinity score.

        Raises
        ------
        ValueError
            If deficits, weights, or supplied function results are invalid.
        """
        return deficit_to_label_score(
            measure_deficit,
            self.deficit_weight,
            score_good=self.score_good,
            score_bad=self.score_bad,
            score_good_options=self.score_good_options,
            score_bad_options=self.score_bad_options,
        )


def measure_normalization_factor(
    measure: object,
    lower_limit: object = -np.inf,
    upper_limit: object = 0.0,
    *,
    normalize_with_measure: bool = False,
) -> FloatArray:
    """Calculate one positive normalization factor per measure column.

    Use limit-based scales first. Optional observation-based scales and a final value of one
    cover missing or unusable scales.

    Parameters
    ----------
    measure : array_like
        Observations with shape ``(n_samples, n_measures)``.
    lower_limit, upper_limit : array_like, optional
        Scalar or one value per measure. NaN is interpreted as an unbounded lower or upper
        limit, respectively.
    normalize_with_measure : bool, default=False
        Whether observed range and absolute mean may be used when neither limit supplies a
        usable scale.

    Returns
    -------
    numpy.ndarray
        Positive normalization factors with shape ``(n_measures,)``.

    Raises
    ------
    ValueError
        If the input shapes are incompatible or a finite lower limit exceeds its
        corresponding upper limit.

    Notes
    -----
    Use this fallback order: finite limit span, absolute upper limit, absolute
    lower limit, then optional observation statistics. The observation statistics are the range
    and absolute mean, in that order. If all scales are unusable, use one. Empty batches
    preserve their declared measure width. Skip observation statistics because those batches
    contain no observations. Observed statistics ignore nonfinite response signals because they
    do not describe a physical scale.
    """

    values = as_samples(measure, name="measure", finite=False)
    n_measure = values.shape[1]
    lower = expand_row(lower_limit, n_measure, name="lower_limit")
    upper = expand_row(upper_limit, n_measure, name="upper_limit")
    lower = np.where(np.isnan(lower), -np.inf, lower)
    upper = np.where(np.isnan(upper), np.inf, upper)
    if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
        raise ValueError("finite lower limits must not exceed upper limits")

    with np.errstate(over="ignore", invalid="ignore"):
        factor = upper - lower

    def unsuitable(candidate: FloatArray) -> BoolArray:
        """Identify nonfinite (NaN or infinite) or non-positive values that require another
        normalization scale.

        Parameters
        ----------
        candidate : numpy.ndarray
            Candidate normalization factors, normally one per measure column.

        Returns
        -------
        numpy.ndarray
            Boolean mask with the same shape as ``candidate``; true entries require another
            normalization fallback.
        """
        return (~np.isfinite(candidate)) | (candidate <= 0.0)

    mask = unsuitable(factor)
    factor[mask] = np.abs(upper[mask])
    mask = unsuitable(factor)
    factor[mask] = np.abs(lower[mask])
    if normalize_with_measure and values.shape[0]:
        observed = np.where(np.isfinite(values), values, np.nan)
        available = np.any(np.isfinite(values), axis=0)
        observed_range = np.full(n_measure, np.nan)
        observed_mean = np.full(n_measure, np.nan)
        with np.errstate(over="ignore", invalid="ignore"):
            observed_range[available] = np.nanmax(observed[:, available], axis=0) - np.nanmin(
                observed[:, available], axis=0
            )
            observed_mean[available] = np.abs(np.nanmean(observed[:, available], axis=0))
        mask = unsuitable(factor)
        factor[mask] = observed_range[mask]
        mask = unsuitable(factor)
        factor[mask] = observed_mean[mask]
    factor[unsuitable(factor)] = 1.0
    return factor


def measure_to_deficit(
    measure: object,
    lower_limit: object = -np.inf,
    upper_limit: object = 0.0,
    normalization_factor: object = np.nan,
    weight: object = 1.0,
    *,
    weight_lower_limit: object | None = None,
    weight_upper_limit: object | None = None,
    normalize_with_measure: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Convert each measure to a weighted deficit relative to its limits.

    Normalize each active limit difference, apply sign-dependent weights, and select the larger
    weighted difference. Positive deficits violate a limit.

    Per-measure vectors match the final axis of the measure matrix and apply to every sample
    row. NumPy performs this shape expansion during arithmetic, called broadcasting. A row shape
    (1, n_measures) has a sample axis of length one, called a singleton dimension. NumPy can
    broadcast that row over all samples without storing repeated input rows.
    compatible arithmetic shape expansion implicit expansion.

    Parameters
    ----------
    measure : array_like
        Real observations without NaN, of shape ``(n_samples, n_measures)``. Negative infinity
        satisfies an upper-only requirement; a finite lower limit rejects it.
    lower_limit, upper_limit : array_like, optional
        Scalar or per-measure admissible limits. NaN denotes an absent limit.
    normalization_factor : array_like, optional
        Positive factor per measure. NaN entries are computed with
        :func:`measure_normalization_factor`.
    weight : array_like, default=1.0
        Positive finite scalar or per-measure weight used for both limits. Multiply positive
        normalized differences by this weight. Divide nonpositive differences by this weight.
    weight_lower_limit, weight_upper_limit : array_like, optional
        Direction-specific weights overriding ``weight``.
    normalize_with_measure : bool, default=False
        Permit observed statistics when an automatic factor cannot be derived from the
        limits.

    Returns
    -------
    deficit : numpy.ndarray
        Weighted signed deficit matrix matching ``measure``. Positive entries violate at
        least one limit; non-positive entries satisfy both.
    normalization_factor : numpy.ndarray
        Factors actually used, with shape ``(n_measures,)``.

    Raises
    ------
    ValueError
        If measures contain NaN, shapes are incompatible, limits are reversed, factors are
        invalid, or weights are not positive and finite. Nonfinite converted deficits from
        finite observations and finite active limits also raise a range diagnostic.

    Notes
    -----
    For a lower limit, the normalized difference is ``d = (lower_limit - measure) / factor``.
    For an upper limit, it is ``d = (measure - upper_limit) / factor``.
    Here ``factor`` is the positive normalization factor for that measure.
    Weight each difference as ``w*d`` when ``d > 0`` and ``d/w`` otherwise.
    Select the larger weighted lower/upper difference.

    Increasing a weight raises violations and moves satisfying margins toward zero.
    Positive weights preserve feasibility signs in exact arithmetic.
    They can change rankings and the controlling limit.
    For example, normalized differences -2 and 2 with weight 2 become -1 and 4.

    Empty batches are valid and return an empty deficit matrix with the same column count plus
    one validated normalization factor per measure. Skip inactive limits before subtraction,
    so matching infinities cannot create NaN. Both inactive limits yield a negative-infinity
    deficit. A mapping evaluator separately preserves raw positive-infinity model rejection,
    including columns without active limits.
    """

    if not isinstance(normalize_with_measure, bool):
        raise TypeError("normalize_with_measure must be boolean")
    _validate_normalization_factor(normalization_factor)
    for name, value in (
        ("weight", weight),
        ("weight_lower_limit", weight_lower_limit),
        ("weight_upper_limit", weight_upper_limit),
    ):
        if value is not None:
            _validate_positive_weights(value, name)
    values = as_samples(measure, name="measure", finite=False)
    if np.any(np.isnan(values)):
        raise ValueError("measure must not contain NaN")
    n_measure = values.shape[1]
    lower = expand_row(lower_limit, n_measure, name="lower_limit")
    upper = expand_row(upper_limit, n_measure, name="upper_limit")
    factor = expand_row(normalization_factor, n_measure, name="normalization_factor").copy()
    lower_weight = expand_row(
        weight if weight_lower_limit is None else weight_lower_limit,
        n_measure,
        name="weight_lower_limit",
    )
    upper_weight = expand_row(
        weight if weight_upper_limit is None else weight_upper_limit,
        n_measure,
        name="weight_upper_limit",
    )
    lower = np.where(np.isnan(lower), -np.inf, lower)
    upper = np.where(np.isnan(upper), np.inf, upper)
    if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
        raise ValueError("finite lower limits must not exceed upper limits")
    if np.any(np.isinf(factor)) or np.any(np.isfinite(factor) & (factor <= 0.0)):
        raise ValueError("normalization factors must be positive finite values or NaN")
    for weights in (lower_weight, upper_weight):
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("deficit weights must be positive finite values")

    automatic = np.isnan(factor)
    if np.any(automatic):
        factor[automatic] = measure_normalization_factor(
            values[:, automatic],
            lower[automatic],
            upper[automatic],
            normalize_with_measure=normalize_with_measure,
        )
    lower_deficit = np.full(values.shape, -np.inf)
    upper_deficit = np.full(values.shape, -np.inf)
    active_lower = np.isfinite(lower)
    active_upper = np.isfinite(upper)
    lower_deficit[:, active_lower] = _scaled_difference(
        lower[active_lower], values[:, active_lower], factor[active_lower]
    )
    upper_deficit[:, active_upper] = _scaled_difference(
        values[:, active_upper], upper[active_upper], factor[active_upper]
    )
    lower_deficit[:, lower == np.inf] = np.inf
    upper_deficit[:, upper == -np.inf] = np.inf
    lower_deficit[(values == np.inf) & (lower == np.inf)] = 0.0
    upper_deficit[(values == -np.inf) & (upper == -np.inf)] = 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        weighted_lower = lower_deficit / lower_weight
        weighted_upper = upper_deficit / upper_weight
        np.multiply(lower_deficit, lower_weight, out=weighted_lower, where=lower_deficit > 0.0)
        np.multiply(upper_deficit, upper_weight, out=weighted_upper, where=upper_deficit > 0.0)
        deficit = np.maximum(weighted_lower, weighted_upper)
    finite_response = (
        np.isfinite(values) & (active_lower | active_upper) & (lower != np.inf) & (upper != -np.inf)
    )
    if np.any(np.isinf(deficit[finite_response])) or np.any(np.isnan(deficit)):
        raise ValueError("normalized deficit is not representable as finite float64")
    return deficit, factor


def _scaled_difference(left: FloatArray, right: FloatArray, factor: FloatArray) -> FloatArray:
    """Return scaled differences and repair overflowing finite subtractions.

    NumPy matches operand shapes from their trailing axes and expands compatible length-one
    axes. This is broadcasting; it lets one per-measure factor apply to every sample row.
    Halving finite operands before subtraction preserves some differences whose unscaled
    subtraction overflows.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        difference = left - right
        result = difference / factor
        overflow = ~np.isfinite(difference) & np.isfinite(left) & np.isfinite(right)
        alternative = (left / 2.0 - right / 2.0) / (factor / 2.0)
    return np.asarray(np.where(overflow, alternative, result), dtype=np.float64)


def finite_solver_residuals(measure_deficit: object, deficit_weight: object = 1.0) -> FloatArray:
    """Adapt signed requirement deficits to finite solver inequality residuals.

    Replace negative infinity with -1 and positive infinity with +1, then apply the weights.
    Keep ordinary finite deficits unchanged before weighting. This translation is solver data;
    retain the original deficits as engineering evidence.

    Parameters
    ----------
    measure_deficit : array_like, shape (n_samples, n_requirements)
        Real signed deficits without NaN. A solver inequality is satisfied at or below zero.
    deficit_weight : array_like, default=1.0
        Positive finite scalar or one weight per requirement.

    Returns
    -------
    numpy.ndarray
        Finite weighted residuals with the input shape. Empty batches and zero-column groups
        retain their declared dimensions.

    Raises
    ------
    ValueError
        If deficits contain NaN, weights are invalid, or weighted residuals overflow.

    Notes
    -----
    This function does not establish final feasibility. Adapters must append an unweighted
    rejection inequality, +1 for a rejected design and -1 otherwise, independently of weights.
    They must also qualify returned designs against the raw evaluation. Solver tolerances can
    otherwise accept a small positive weighted residual or a finite objective placeholder.
    """
    deficits = as_samples(measure_deficit, name="measure_deficit", finite=False)
    if np.any(np.isnan(deficits)):
        raise ValueError("deficits must not contain NaN")
    _validate_positive_weights(deficit_weight, "deficit_weight")
    weights = expand_row(deficit_weight, deficits.shape[1], name="deficit_weight")
    residuals = np.where(
        np.isneginf(deficits), -1.0, np.where(np.isposinf(deficits), 1.0, deficits)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        residuals = residuals * weights
    if np.any(~np.isfinite(residuals)):
        raise ValueError("weighted solver residual is not representable as finite float64")
    return np.asarray(residuals, dtype=np.float64)


def deficit_to_label_score(
    measure_deficit: object,
    deficit_weight: object = 1.0,
    *,
    score_good: ScoreFunction | str | None = None,
    score_bad: ScoreFunction | str | None = None,
    score_good_options: ScoreOptions = None,
    score_bad_options: ScoreOptions = None,
) -> tuple[BoolArray, FloatArray]:
    """Return satisfaction labels and ranking scores for deficit rows.

    Labels require every deficit to be non-positive. A margin is the distance below a
    requirement limit. Default good scores use a weighted product of margins with normalized
    weight exponents. Bad scores use a Euclidean norm: the square root of the summed squared
    weighted violations.

    One weight vector applies across sample rows through NumPy broadcasting, which expands
    compatible shapes during arithmetic. Each row total becomes a column with shape (n_samples,
    1). Its final axis has one entry, a singleton dimension, so broadcasting normalizes every
    requirement in that row. A supplied scorer invoked here is a callback.

    Parameters
    ----------
    measure_deficit : array_like
        Signed deficits with shape ``(n_samples, n_requirements)``. Non-positive rows are
        labeled good. Negative infinity denotes an automatically satisfied requirement.
        Positive infinity explicitly rejects the design in this requirement group.
    deficit_weight : array_like, default=1.0
        Positive scalar or one positive weight per requirement.
    score_good, score_bad : callable or {"worst-case", "max"}, optional
        Function or callable object for satisfying and violating rows. Without supplied
        functions, good rows use a negative weighted geometric mean of margins and bad rows
        use the weighted Euclidean norm of violations. Custom good scorers receive signed
        deficits with NaN at inactive requirements. Custom bad scorers receive nonnegative
        violations with zero at inactive or satisfied requirements.
    score_good_options, score_bad_options : sequence or mapping, optional
        Extra scorer arguments. An ordered sequence supplies positional arguments. A
        dictionary-like mapping supplies arguments by keyword name.

    Returns
    -------
    label : numpy.ndarray
        Boolean vector of shape ``(n_samples,)``; true means every deficit is non-positive.
    score : numpy.ndarray
        One score per sample. Explicitly rejected rows receive positive infinity and are
        excluded from custom scoring callbacks. Other scores must be finite. Default scores
        are non-positive for good samples and
        positive for bad samples. Negative-infinity requirements are neutral: geometric
        weights are normalized over finite requirements per row, and every built-in good
        scorer returns -1 for all-inactive rows, including rows with no requirements.
        Geometric scores are invariant to common positive weight scaling; violation norms
        use absolute weights.

    Raises
    ------
    TypeError
        If supplied function options are neither a mapping, non-string sequence, nor
        ``None``.
    ValueError
        If deficits, weights, scoring modes, or supplied function results are invalid.

    Notes
    -----
    An option mapping gives the scorer Python keyword arguments. An option sequence gives it
    positional arguments. When no options are supplied, call the scorer with the two documented
    arguments.
    Inactive-channel markers let a custom good scorer omit unconstrained requirements.
    Custom bad scorers receive only violations because satisfying margins must not offset
    a violated requirement. Labels remain determined by the original deficits.
    """

    _validate_scoring_configuration(score_good, score_good_options, "score_good")
    _validate_scoring_configuration(score_bad, score_bad_options, "score_bad")
    _validate_positive_weights(deficit_weight, "deficit_weight")
    deficits = as_samples(measure_deficit, name="measure_deficit", finite=False).copy()
    if np.any(np.isnan(deficits)):
        raise ValueError("deficits must not contain NaN")
    rejected = np.any(deficits == np.inf, axis=1)
    worst = np.max(deficits, axis=1) if deficits.shape[1] else np.full(deficits.shape[0], -np.inf)
    label = np.asarray(worst <= 0.0, dtype=np.bool_)
    weights = expand_row(deficit_weight, deficits.shape[1], name="deficit_weight")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("deficit weights must be positive finite values")
    deficits[deficits == -np.inf] = np.nan
    violated = np.where(np.isnan(deficits), 0.0, np.maximum(deficits, 0.0))
    score = np.empty(deficits.shape[0], dtype=np.float64)
    score[rejected] = np.inf

    bad = ~label & ~rejected
    if np.any(bad):
        if score_bad is None:
            with np.errstate(over="ignore"):
                score[bad] = np.hypot.reduce(violated[bad] * weights, axis=1)
        elif isinstance(score_bad, str) and score_bad.casefold() in {"worst-case", "max"}:
            score[bad] = np.nanmax(deficits[bad] * weights, axis=1)
        elif callable(score_bad):
            score[bad] = _validate_custom_score(
                _invoke_score(score_bad, violated[bad], weights, score_bad_options),
                int(np.sum(bad)),
            )
        else:
            raise ValueError("invalid score_bad value")

    if np.any(label):
        if score_good is None:
            good = deficits[label]
            active = ~np.isnan(good)
            active_weights = np.where(active, weights, 0.0)
            maxima = np.max(active_weights, axis=1, initial=0.0)
            maxima[maxima == 0.0] = 1.0
            scaled_weights = active_weights / maxima[:, None]
            totals = np.sum(scaled_weights, axis=1)
            totals[totals == 0.0] = 1.0
            exponents = scaled_weights / totals[:, None]
            margins = np.where(active & (good != 0.0), np.abs(good), 1.0)
            score[label] = -np.exp(np.sum(exponents * np.log(margins), axis=1))
            score[np.flatnonzero(label)[np.any(active & (good == 0.0), axis=1)]] = 0.0
        elif isinstance(score_good, str) and score_good.casefold() in {"worst-case", "max"}:
            with np.errstate(over="ignore"):
                score[label] = np.max(
                    np.where(np.isnan(deficits[label]), -np.inf, deficits[label]) * weights,
                    axis=1,
                    initial=-np.inf,
                )
            score[label & np.all(np.isnan(deficits), axis=1)] = -1.0
        elif callable(score_good):
            score[label] = _validate_custom_score(
                _invoke_score(score_good, deficits[label], weights, score_good_options),
                int(np.sum(label)),
            )
        else:
            raise ValueError("invalid score_good value")
    if np.any(~np.isfinite(score[~rejected])):
        raise ValueError("score calculation produced a nonfinite value")
    return label, score


def _validate_custom_score(value: object, expected_size: int) -> FloatArray:
    """Convert a custom score result and require one finite value per selected sample."""
    result = as_float_array(value, name="custom score").reshape(-1)
    if result.size != expected_size or not np.all(np.isfinite(result)):
        raise ValueError("custom score must return one finite value per sample")
    return result


def _validate_scoring_configuration(
    scorer: ScoreFunction | str | None,
    options: ScoreOptions,
    name: str,
) -> None:
    """Validate good and bad scoring rules even when no rows need one of them.

    Checking both configurations before selecting rows makes validity independent of the data.
    """
    if (
        scorer is not None
        and not callable(scorer)
        and (not isinstance(scorer, str) or scorer.casefold() not in {"worst-case", "max"})
    ):
        raise ValueError(f"invalid {name} value")
    if (
        options is not None
        and not isinstance(options, Mapping)
        and (not isinstance(options, Sequence) or isinstance(options, (str, bytes, bytearray)))
    ):
        raise TypeError(f"{name}_options must be a mapping, non-string sequence, or None")


def _validate_positive_weights(value: object, name: str) -> None:
    """Reject invalid weights before repeating them across output columns.

    Checking the supplied values first also catches invalid weights when there are no columns.
    """
    weights = as_float_array(value, name=name)
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError(f"{name} must contain positive finite weights")


def _validate_normalization_factor(value: object) -> None:
    """Validate explicit divisors and preserve NaN as a request for automatic normalization."""
    factors = as_float_array(value, name="normalization_factor")
    if np.any(np.isinf(factors)) or np.any(np.isfinite(factors) & (factors <= 0.0)):
        raise ValueError("normalization_factor must contain positive finite values or NaN")


def _invoke_score(
    function: ScoreFunction,
    deficits: FloatArray,
    weights: FloatArray,
    options: ScoreOptions,
) -> object:
    """Call a custom scorer with positional or keyword options.

    If options are ``None``, add no arguments. Expand dictionary-like mappings by keyword name
    and ordered sequences by position. This supports both keyword options and
    ordered option cells.
    """

    if options is None:
        return function(deficits, weights)
    if isinstance(options, Mapping):
        return function(deficits, weights, **dict(options))
    if isinstance(options, Sequence) and not isinstance(options, (str, bytes, bytearray)):
        return function(deficits, weights, *options)
    raise TypeError("score options must be a mapping, a non-string sequence, or None")


def requirement_space_labels(
    requirement_space: RequirementSpace | str,
    is_good_performance: object,
    is_physically_feasible: object,
) -> tuple[BoolArray, BoolArray]:
    """Combine performance and feasibility labels into acceptance and usefulness labels.

    The selected requirement space defines the Boolean combination of the two input labels.

    Parameters
    ----------
    requirement_space : RequirementSpace or str
        Combination convention, accepted case-insensitively.
    is_good_performance, is_physically_feasible : array_like of bool
        Equally shaped Boolean labels.

    Returns
    -------
    is_acceptable, is_useful : numpy.ndarray
        Boolean arrays with the input shape. Their definitions are: ``Omega0`` uses ``(good,
        true)``, ``Omega1`` uses ``(good & feasible, true)``, ``Omega2`` uses ``(good,
        feasible)``, and ``Omega3`` uses ``(good | ~feasible, feasible)``.

    Raises
    ------
    ValueError
        If labels are not equally shaped Boolean arrays or the requirement space is unknown.
    """

    good = np.asarray(is_good_performance)
    feasible = np.asarray(is_physically_feasible)
    if good.dtype != np.bool_ or feasible.dtype != np.bool_ or good.shape != feasible.shape:
        raise ValueError("labels must be equally sized boolean arrays")
    kind = RequirementSpace.parse(requirement_space)
    if kind is RequirementSpace.OMEGA_0:
        return good.copy(), np.ones_like(feasible)
    if kind is RequirementSpace.OMEGA_1:
        return good & feasible, np.ones_like(feasible)
    if kind is RequirementSpace.OMEGA_2:
        return good.copy(), feasible.copy()
    return good | ~feasible, feasible.copy()
