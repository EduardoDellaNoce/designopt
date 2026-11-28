# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Convert design measures into requirement deficits, labels, and ranking scores.

A non-positive deficit satisfies a requirement. A positive deficit violates it. Normalization
makes measure scales comparable. Weights control the importance of limits and ranking criteria.
``coerce_evaluation`` converts every evaluator result with one contract, which all DesignOptPy
packages share.

Supported numeric domain: ordinary engineering magnitudes in double precision.
Normalized deficits use the plain formulas (lower_limit - measure) / factor and
(measure - upper_limit) / factor. They do not rescale differences that leave the float64 range.
A deficit, weighted solver residual, or score that is not finite for finite inputs raises
ValueError that names the quantity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_output_group,
    as_samples,
    expand_row,
)
from designoptpy.core.choices import parse_choice

type Metadata = object


class RequirementSpace(StrEnum):
    """Define how performance and physical feasibility determine acceptance and usefulness.

    The four spaces are the requirement spaces ``Omega0`` through ``Omega3``. An
    enum is an enumeration: a named set of permitted values. :meth:`parse` accepts named members
    or their string values under the choice-name rule of :mod:`designoptpy.core.choices`.
    """

    OMEGA_0 = "Omega0"
    OMEGA_1 = "Omega1"
    OMEGA_2 = "Omega2"
    OMEGA_3 = "Omega3"

    @classmethod
    def parse(cls, value: RequirementSpace | str) -> RequirementSpace:
        """Accept a requirement-space enumeration or its name.

        Parameters
        ----------
        value : RequirementSpace or str
            Enumeration member or one of ``"Omega0"`` through ``"Omega3"``, matched under the
            choice-name rule of :mod:`designoptpy.core.choices`.

        Returns
        -------
        RequirementSpace
            Normalized enumeration member.

        Raises
        ------
        TypeError
            If ``value`` is neither a member nor a string.
        ValueError
            If ``value`` is not a supported requirement-space name.
        """

        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"requirement space must be RequirementSpace or str, not {type(value).__name__}"
            )
        return parse_choice(value, cls, name="requirement space")


@dataclass(frozen=True, slots=True, eq=False)
class DesignEvaluation(ImmutableArrayRecord):
    """Store performance and physical feasibility deficits with one design per row.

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

    Raises
    ------
    ValueError
        If a deficit matrix is not real and two-dimensional, the row counts differ, or a
        deficit is NaN.

    Notes
    -----
    Non-positive deficits satisfy their corresponding requirements. Negative infinity may
    represent an unbounded or automatically satisfied requirement. Positive infinity explicitly
    rejects the affected design. NaN is malformed data. Arrays are copied into read-only
    ``float64`` snapshots, including after saving and restoring with Python pickle.
    """

    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    metadata: Metadata | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Validate deficit matrices and store independent, read-only copies.

        No input arguments. The method reads ``performance_deficit``,
        ``physical_feasibility_deficit``, and opaque ``metadata`` from this record's
        initializer.

        Returns
        -------
        None
            The method stores real ``float64`` matrices of shapes ``(n_samples, n_performance)``
            and ``(n_samples, n_physical)`` in place. Unequal row counts or NaN raise
            ``ValueError``. Metadata remains borrowed.

        Notes
        -----
        Each row describes one design. Nonpositive deficits satisfy requirements; ``+inf``
        rejects a design and ``-inf`` can mark an unbounded requirement. Matching rows preserve
        that design pairing. Snapshot copying prevents later input writes from changing results.
        """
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

        No input arguments.

        Returns
        -------
        numpy.ndarray of bool, shape (n_samples,)
            True when either deficit group contains positive infinity. Finite positive
            deficits violate requirements but do not indicate an unavailable model result.
            :func:`measure_to_deficit` gives positive infinity only for an infinite measure on
            the violating side of a finite limit, or, with ``reject_positive_infinity=True``,
            for every measure of ``+inf``. Limits alone never give it: a lower limit of
            ``+inf`` or an upper limit of ``-inf`` raises ``ValueError`` instead.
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

    def evaluate(self, design_sample: FloatArray, /) -> EvaluationResponse:
        """Evaluate a design matrix with one design per row.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Design matrix with shape ``(n_samples, n_dimensions)``. Callers pass it by
            position, not as ``design_sample=``.

        Returns
        -------
        EvaluationResponse
            Performance and physical feasibility deficits for every row, as a
            :class:`DesignEvaluation` or a ``(performance_deficit[,
            physical_feasibility_deficit[, metadata]])`` tuple. Consumers convert the result
            with :func:`coerce_evaluation`.
        """


# Return forms of an evaluator function or an ``evaluate`` method: a DesignEvaluation or a
# tuple ``(performance_deficit[, physical_feasibility_deficit[, metadata]])`` whose None
# entries mark groups without requirements. ``coerce_evaluation`` converts each form to a
# DesignEvaluation. It also accepts an object with the three DesignEvaluation attribute names,
# which this type does not name.
type EvaluationResponse = (
    DesignEvaluation
    | tuple[ArrayLike | None]
    | tuple[ArrayLike | None, ArrayLike | None]
    | tuple[ArrayLike | None, ArrayLike | None, Metadata]
)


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
    :func:`~designoptpy.core.arrays.as_output_group`. For example, an empty vector, such as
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
        result such as :class:`~designoptpy.core.mapping.MappingResult`, and an object that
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
        Scalar or per-measure admissible limits; NaN denotes an absent limit. A lower limit
        of ``+inf`` or an upper limit of ``-inf`` admits no measure, so the construction raises
        ``ValueError`` for it, with the message of :func:`measure_to_deficit`.
    normalization_factor : array_like, optional
        Positive finite divisors, or NaN for automatic limit-based factors.
    weight : array_like, default=1.0
        Positive finite common limit weights. The conversion multiplies positive normalized
        differences by these weights and divides nonpositive normalized differences by them.
    weight_lower_limit, weight_upper_limit : array_like or None, optional
        Direction-specific weights overriding ``weight``.
    normalize_with_measure : bool, default=False
        If True, automatic normalization may use observed statistics. For comparable batches,
        retain the factors returned from a reference batch and create a policy with those
        explicit factors before converting other batches.
    reject_positive_infinity : bool, default=False
        If True, every measure of ``+inf`` gets a deficit of ``+inf``, whatever the limits of
        its column. Use it when ``+inf`` marks a design that the model rejected. See
        :func:`measure_to_deficit`.

    Raises
    ------
    TypeError
        If ``normalize_with_measure`` or ``reject_positive_infinity`` is not Boolean.
    ValueError
        If finite limits are reversed, or a lower limit is ``+inf`` or an upper limit is
        ``-inf``. Also if two settings with more than one entry have different entry counts.
        Also if factors are invalid or weights are not positive and finite. The messages are
        those of :func:`measure_to_deficit`.

    Notes
    -----
    A positive normalized difference violates a limit. A nonpositive difference satisfies it.
    For difference ``d`` and weight ``w``, the weighted difference is ``w*d`` when ``d > 0``
    and ``d/w`` otherwise. The larger weighted lower/upper difference determines the deficit.
    Increasing a weight raises violations and moves satisfying margins toward zero.
    Positive weights preserve feasibility signs in exact arithmetic.
    They can change rankings and the controlling limit.

    The policy validates its settings once, at construction. It keeps them in prepared form:
    absent limits as infinities, and one entry per measure column, or one entry for every
    column when all settings are scalars. Without ``normalize_with_measure``, the automatic
    factors depend on the limits only, so the policy computes them once too.
    :meth:`convert` then checks only the measures. A frozen policy cannot change; a new
    policy, for example from :func:`dataclasses.replace`, validates its settings again. Each
    conversion gives the same deficits and factors as :func:`measure_to_deficit` with the
    same settings.
    """

    lower_limit: ArrayLike = -np.inf
    upper_limit: ArrayLike = 0.0
    normalization_factor: ArrayLike = np.nan
    weight: ArrayLike = 1.0
    weight_lower_limit: ArrayLike | None = None
    weight_upper_limit: ArrayLike | None = None
    normalize_with_measure: bool = False
    reject_positive_infinity: bool = False
    _settings: _DeficitSettings = field(
        init=False, repr=False, compare=False, metadata={"immutable": "opaque"}
    )

    def __post_init__(self) -> None:
        """Validate conversion settings and prepare their reusable representation.

        No input arguments. The method reads the limit, normalization, weight, and Boolean
        fields documented by :class:`DeficitConversionPolicy`.

        Returns
        -------
        None
            The method stores prepared settings in ``_settings`` and snapshots supported
            configuration values. Invalid limits, factors, weights, widths, or switches raise
            the constructor errors.

        Notes
        -----
        Scalar settings apply to every measure column. Vector settings must have a common width.
        Positive finite weights preserve deficit signs in exact arithmetic. NaN factors request
        automatic normalization; measure-dependent factors remain pending until conversion.
        Preparing fixed factors once keeps later conversions on the same scale.
        """
        if not isinstance(self.normalize_with_measure, bool):
            raise TypeError("normalize_with_measure must be boolean")
        if not isinstance(self.reject_positive_infinity, bool):
            raise TypeError("reject_positive_infinity must be boolean")
        # Reversed limits are reported before invalid factors and weights, as before.
        lower = as_float_array(self.lower_limit, name="lower_limit").reshape(-1)
        upper = as_float_array(self.upper_limit, name="upper_limit").reshape(-1)
        if lower.size == upper.size or lower.size == 1 or upper.size == 1:
            lower, upper = np.broadcast_arrays(lower, upper)
            if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
                raise ValueError("finite lower limits must not exceed upper limits")
        _validate_factors_and_weights(
            self.normalization_factor,
            self.weight,
            self.weight_lower_limit,
            self.weight_upper_limit,
        )
        settings = _deficit_settings(
            self.lower_limit,
            self.upper_limit,
            self.normalization_factor,
            self.weight,
            self.weight_lower_limit,
            self.weight_upper_limit,
            normalize_with_measure=self.normalize_with_measure,
            width=None,
        )
        object.__setattr__(self, "_settings", settings)
        ImmutableArrayRecord.__post_init__(self)

    def convert(self, measure: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Convert a measure batch to deficits and return the normalization factors used.

        Parameters
        ----------
        measure : array_like
            Real matrix without NaN, of shape ``(n_samples, n_measures)``. Signed infinities
            retain explicit requirement signals.

        Returns
        -------
        deficit, normalization_factor : numpy.ndarray
            Signed weighted deficits with the measure shape, and one positive finite divisor
            per measure column.

        Raises
        ------
        ValueError
            If the measures contain NaN or are not a real matrix. Also if a setting with more
            than one entry does not have one entry per measure column. Also if a deficit is not
            representable. The messages are those of :func:`measure_to_deficit`.
        """
        values = as_samples(measure, name="measure", finite=False)
        if np.any(np.isnan(values)):
            raise ValueError("measure must not contain NaN")
        return self._settings.convert(
            values, reject_positive_infinity=self.reject_positive_infinity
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
        Custom scorer or a rule name, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`. ``score_good`` accepts
        ``"geometric-mean"`` and ``"worst-case"``. ``score_bad`` accepts ``"euclidean-norm"`` and
        ``"worst-case"``. None selects the default rule: ``"geometric-mean"`` for good rows and
        ``"euclidean-norm"`` for bad rows. Supplied function objects retain their identity.
        ``"worst-case"`` returns the largest weighted active deficit: a positive deficit is
        multiplied by its weight and a non-positive margin is divided by it, as in
        :func:`measure_to_deficit`. For example, margins ``[-0.5, -1]`` with weights
        ``[2, 1]`` give ``-0.25``.
    score_good_options, score_bad_options : sequence, mapping or None, optional
        Independent copies passed to the matching scorer. A sequence supplies ordered
        positional arguments. A mapping supplies keyword/value pairs.

    Raises
    ------
    TypeError
        If scorer options are neither a mapping, a non-string sequence, nor None.
    ValueError
        If a scorer is neither callable, None, nor a rule name of its group, or a weight is
        not positive and finite.
    """

    deficit_weight: ArrayLike = 1.0
    score_good: ScoreFunction | str | None = None
    score_bad: ScoreFunction | str | None = None
    score_good_options: ScoreOptions = None
    score_bad_options: ScoreOptions = None

    def __post_init__(self) -> None:
        """Validate scorers and retain independent copies of supported option values.

        No input arguments. The method reads ``deficit_weight``, ``score_good``, ``score_bad``,
        and their option collections from this policy.

        Returns
        -------
        None
            The method snapshots supported settings in place. Invalid scorer modes or
            nonpositive or nonfinite weights raise ``ValueError``. Invalid option types raise
            ``TypeError``.

        Notes
        -----
        Scorer functions remain the same objects. Positive finite weights adjust ranking while
        preserving satisfaction signs. Requirement-width checks wait until a deficit batch is known.
        """
        for name in ("score_good", "score_bad"):
            object.__setattr__(
                self,
                name,
                _validate_scoring_configuration(
                    getattr(self, name), getattr(self, f"{name}_options"), name
                ),
            )
        _validate_positive_weights(self.deficit_weight, "deficit_weight")
        ImmutableArrayRecord.__post_init__(self)

    def score(self, measure_deficit: ArrayLike) -> tuple[BoolArray, FloatArray]:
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

        Notes
        -----
        The constructor already checked the scorers and the weights, and the record is
        frozen, so the method calls the scoring arithmetic without checking them again.
        """
        return _label_score(
            measure_deficit,
            self.deficit_weight,
            self.score_good,
            self.score_bad,
            self.score_good_options,
            self.score_bad_options,
        )


def measure_normalization_factor(
    measure: ArrayLike,
    lower_limit: ArrayLike = -np.inf,
    upper_limit: ArrayLike = 0.0,
    *,
    normalize_with_measure: bool = False,
) -> FloatArray:
    """Calculate one positive normalization factor per measure column.

    The function uses limit-based scales first. Optional observation-based scales and a final
    value of one cover missing or unusable scales.

    Parameters
    ----------
    measure : array_like
        Real observations with shape ``(n_samples, n_measures)``. Entries that are NaN or
        infinite do not affect the factors.
    lower_limit, upper_limit : array_like, optional
        Scalar or one value per measure. NaN is interpreted as an unbounded lower or upper
        limit, respectively.
    normalize_with_measure : bool, default=False
        Whether observed range and absolute mean may be used when neither limit supplies a
        usable scale.

    Returns
    -------
    numpy.ndarray
        Positive finite normalization factors with shape ``(n_measures,)``.

    Raises
    ------
    ValueError
        If the input shapes are incompatible or a finite lower limit exceeds its
        corresponding upper limit.

    Notes
    -----
    The fallback order is the finite limit span, the absolute upper limit, the absolute lower
    limit, then optional observation statistics. The observation statistics are the range
    and absolute mean, in that order. If all scales are unusable, the factor is one. Empty
    batches preserve their declared measure width and skip observation statistics, because
    they contain no observations. Observed statistics ignore nonfinite response signals because
    they do not describe a physical scale.
    """

    values = as_samples(measure, name="measure", finite=False)
    n_measure = values.shape[1]
    lower = expand_row(lower_limit, n_measure, name="lower_limit")
    upper = expand_row(upper_limit, n_measure, name="upper_limit")
    lower = np.where(np.isnan(lower), -np.inf, lower)
    upper = np.where(np.isnan(upper), np.inf, upper)
    if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
        raise ValueError("finite lower limits must not exceed upper limits")

    # An overflowing span is unsuitable and takes the next documented fallback, abs(upper).
    with np.errstate(over="ignore", invalid="ignore"):
        factor = upper - lower

    def unsuitable(candidate: FloatArray) -> BoolArray:
        """Identify factors that are NaN, infinite, or non-positive and need a fallback scale.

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
    measure: ArrayLike,
    lower_limit: ArrayLike = -np.inf,
    upper_limit: ArrayLike = 0.0,
    normalization_factor: ArrayLike = np.nan,
    weight: ArrayLike = 1.0,
    *,
    weight_lower_limit: ArrayLike | None = None,
    weight_upper_limit: ArrayLike | None = None,
    normalize_with_measure: bool = False,
    reject_positive_infinity: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Convert each measure to a weighted deficit relative to its limits.

    The function normalizes each active limit difference, applies sign-dependent weights, and
    selects the larger weighted difference. Positive deficits violate a limit.

    Per-measure vectors match the final axis of the measure matrix and apply to every sample
    row. NumPy performs this shape expansion during arithmetic, called broadcasting. A row shape
    (1, n_measures) has a sample axis of length one, called a singleton dimension. NumPy can
    broadcast that row over all samples without storing repeated input rows.

    Parameters
    ----------
    measure : array_like
        Real observations without NaN, of shape ``(n_samples, n_measures)``. Negative infinity
        satisfies an upper-only requirement; a finite lower limit rejects it. Positive
        infinity satisfies a lower-only requirement unless ``reject_positive_infinity`` is
        true; a finite upper limit rejects it.
    lower_limit, upper_limit : array_like, optional
        Scalar or per-measure admissible limits. NaN denotes an absent limit.
    normalization_factor : array_like, optional
        Positive factor per measure. NaN entries are computed with
        :func:`measure_normalization_factor`.
    weight : array_like, default=1.0
        Positive finite scalar or per-measure weight used for both limits. The conversion
        multiplies positive normalized differences by this weight and divides nonpositive
        differences by it.
    weight_lower_limit, weight_upper_limit : array_like, optional
        Direction-specific weights overriding ``weight``.
    normalize_with_measure : bool, default=False
        If True, observed statistics may supply an automatic factor that the limits cannot
        give.
    reject_positive_infinity : bool, default=False
        If True, every measure of ``+inf`` gets a deficit of ``+inf``, whatever the limits of
        its column. The default treats ``+inf`` like any other measure value.

    Returns
    -------
    deficit : numpy.ndarray
        Weighted signed deficit matrix matching ``measure``. Positive entries violate at
        least one limit; non-positive entries satisfy both.
    normalization_factor : numpy.ndarray
        Factors actually used, with shape ``(n_measures,)``.

    Raises
    ------
    TypeError
        If ``normalize_with_measure`` or ``reject_positive_infinity`` is not Boolean.
    ValueError
        If measures contain NaN, shapes are incompatible, or limits are reversed. Also if a
        lower limit is ``+inf`` or an upper limit is ``-inf``. Also if factors are invalid or
        weights are not positive and finite. A deficit that is not finite for a finite
        observation and a finite active limit also raises. The module docstring states the
        supported numeric domain.

    Notes
    -----
    A lower limit of ``+inf`` or an upper limit of ``-inf`` is a restrictive infinite limit.
    No measure can satisfy it, so it describes a configuration error, not a model result.
    Converting it to a positive-infinity deficit would label every design as rejected by the
    model (see :attr:`DesignEvaluation.model_rejected`). Such a limit therefore raises
    ``ValueError``. An absent limit is NaN, ``-inf`` for a lower limit, or ``+inf`` for an
    upper limit.

    For a lower limit, the normalized difference is ``d = (lower_limit - measure) / factor``.
    For an upper limit, it is ``d = (measure - upper_limit) / factor``.
    Here ``factor`` is the positive normalization factor for that measure.
    Each difference is weighted as ``w*d`` when ``d > 0`` and ``d/w`` otherwise.
    The deficit is the larger weighted lower/upper difference.

    Increasing a weight raises violations and moves satisfying margins toward zero.
    Positive weights preserve feasibility signs in exact arithmetic.
    They can change rankings and the controlling limit.
    For example, normalized differences -2 and 2 with weight 2 become -1 and 4.

    Empty batches are valid and return an empty deficit matrix with the same column count plus
    one validated normalization factor per measure. The function skips inactive limits before
    subtraction, so matching infinities cannot create NaN. Both inactive limits yield a
    negative-infinity deficit.

    By default, the limits alone decide the deficit of an infinite measure. A measure of
    ``+inf`` therefore satisfies a lower-only limit, and a column without active limits gives
    ``-inf``. A model can also return ``+inf`` to signal that it rejected a design, for
    example after a failed physical evaluation. That signal must reject the design in every
    column, including columns without an active upper limit.
    ``reject_positive_infinity=True`` applies this rule: every measure of ``+inf`` gives a
    deficit of ``+inf``, so :attr:`DesignEvaluation.model_rejected` reports the design.
    """

    if not isinstance(normalize_with_measure, bool):
        raise TypeError("normalize_with_measure must be boolean")
    if not isinstance(reject_positive_infinity, bool):
        raise TypeError("reject_positive_infinity must be boolean")
    # Validate the supplied factors and weights first, before the measures, as before.
    _validate_factors_and_weights(
        normalization_factor, weight, weight_lower_limit, weight_upper_limit
    )
    values = as_samples(measure, name="measure", finite=False)
    if np.any(np.isnan(values)):
        raise ValueError("measure must not contain NaN")
    settings = _deficit_settings(
        lower_limit,
        upper_limit,
        normalization_factor,
        weight,
        weight_lower_limit,
        weight_upper_limit,
        normalize_with_measure=normalize_with_measure,
        width=values.shape[1],
    )
    return settings.convert(values, reject_positive_infinity=reject_positive_infinity)


@dataclass(frozen=True, slots=True, eq=False)
class _DeficitSettings:
    """Store the validated settings of one measure-to-deficit conversion.

    :func:`_deficit_settings` builds this record once, and :meth:`convert` applies it to each
    measure batch. Each array has ``width`` entries, one per measure column, or one entry for
    every column when ``width`` is ``None``.

    Attributes
    ----------
    lower, upper : numpy.ndarray
        Limits with ``-inf`` for an absent lower limit and ``+inf`` for an absent upper limit.
    factor : numpy.ndarray
        Positive normalization factors. NaN marks an automatic factor that needs the observed
        measures, which happens only with ``normalize_with_measure``.
    lower_weight, upper_weight : numpy.ndarray
        Positive finite weights of the lower and upper limits.
    active_lower, active_upper : numpy.ndarray
        Boolean masks of the finite (active) lower and upper limits.
    automatic : numpy.ndarray
        Boolean mask of the NaN entries of ``factor``.
    width : int or None
        Required measure column count, or ``None`` when every setting is a scalar.
    vector_name : str or None
        Name of the first setting with one entry per column when ``width`` was inferred. A
        batch with another column count raises the error of that setting, as
        :func:`~designoptpy.core.arrays.expand_row` does. ``None`` when the width was given,
        because :func:`_deficit_settings` then already checked it.
    normalize_with_measure : bool
        Whether the automatic factors may use observed statistics.
    """

    lower: FloatArray
    upper: FloatArray
    factor: FloatArray
    lower_weight: FloatArray
    upper_weight: FloatArray
    active_lower: BoolArray
    active_upper: BoolArray
    automatic: BoolArray
    width: int | None
    vector_name: str | None
    normalize_with_measure: bool

    def convert(
        self, values: FloatArray, *, reject_positive_infinity: bool
    ) -> tuple[FloatArray, FloatArray]:
        """Convert a validated measure matrix to deficits with these settings.

        Parameters
        ----------
        values : numpy.ndarray
            Real measure matrix without NaN, of shape ``(n_samples, n_measures)``.
        reject_positive_infinity : bool
            Give a deficit of ``+inf`` to every measure of ``+inf``.

        Returns
        -------
        deficit, normalization_factor : numpy.ndarray
            Weighted signed deficits with the shape of ``values``, and a new array of the
            factors used, one per measure column.

        Raises
        ------
        ValueError
            If ``n_measures`` differs from ``width``, or a deficit of a finite measure with a
            finite active limit is not representable as a finite float64.

        Notes
        -----
        The arithmetic is that of :func:`measure_to_deficit`: elementwise, so a setting that
        applies to every column gives the same values as its repeated row.

        A limit direction without an active limit gives ``-inf`` in every column. For
        measures without NaN, ``-inf`` is the identity of ``np.maximum``, so the method skips
        that direction. The default upper-only limits therefore compute one direction only. A
        group without columns returns at once.
        """
        n_measure = values.shape[1]
        if self.width is not None and self.width != n_measure:
            raise ValueError(f"{self.vector_name} must be scalar or contain {n_measure} entries")
        if n_measure == 0:
            # A group without columns has no requirement and needs no factor.
            return np.empty(values.shape, dtype=np.float64), np.empty(0, dtype=np.float64)
        shape = (n_measure,)
        lower = np.broadcast_to(self.lower, shape)
        upper = np.broadcast_to(self.upper, shape)
        active_lower = np.broadcast_to(self.active_lower, shape)
        active_upper = np.broadcast_to(self.active_upper, shape)
        factor = np.array(np.broadcast_to(self.factor, shape))
        automatic = np.broadcast_to(self.automatic, shape)
        if np.any(automatic):
            factor[automatic] = measure_normalization_factor(
                values[:, automatic],
                lower[automatic],
                upper[automatic],
                normalize_with_measure=self.normalize_with_measure,
            )
        lower_weight = np.broadcast_to(self.lower_weight, shape)
        upper_weight = np.broadcast_to(self.upper_weight, shape)
        weighted_lower = (
            _weighted_limit_deficit(
                values, lower, factor, lower_weight, active_lower, is_lower=True
            )
            if np.any(active_lower)
            else None
        )
        weighted_upper = (
            _weighted_limit_deficit(
                values, upper, factor, upper_weight, active_upper, is_lower=False
            )
            if np.any(active_upper)
            else None
        )
        # The deficit is the larger weighted difference of the two limit directions. A skipped
        # direction would give -inf in every column, so the other direction is the deficit.
        if weighted_lower is not None and weighted_upper is not None:
            deficit = np.maximum(weighted_lower, weighted_upper)
        elif weighted_lower is not None:
            deficit = weighted_lower
        elif weighted_upper is not None:
            deficit = weighted_upper
        else:
            deficit = np.full(values.shape, -np.inf)
        if reject_positive_infinity:
            # A +inf measure is the model's rejection signal, so it overrides every limit.
            deficit[values == np.inf] = np.inf
        # An all-finite deficit matrix passes the detailed check, so it runs only otherwise.
        if not np.all(np.isfinite(deficit)):
            finite_response = np.isfinite(values) & (active_lower | active_upper)
            if np.any(np.isinf(deficit[finite_response])) or np.any(np.isnan(deficit)):
                raise ValueError("normalized deficit is not representable as finite float64")
        return deficit, factor


def _weighted_limit_deficit(
    values: FloatArray,
    limit: FloatArray,
    factor: FloatArray,
    weight: FloatArray,
    active: BoolArray,
    *,
    is_lower: bool,
) -> FloatArray:
    """Normalize and weight the limit differences of one direction, lower or upper.

    Parameters
    ----------
    values : numpy.ndarray
        Real measure matrix without NaN, of shape ``(n_samples, n_measures)``.
    limit, factor, weight : numpy.ndarray
        Limits, positive finite normalization factors, and positive finite weights of this
        direction, one entry per measure column.
    active : numpy.ndarray
        Boolean mask of the columns with a finite limit in this direction.
    is_lower : bool
        True for the lower direction, with difference ``limit - values``. False for the upper
        direction, with difference ``values - limit``.

    Returns
    -------
    numpy.ndarray
        Weighted normalized differences with the shape of ``values``. A normalized difference
        ``d`` becomes ``w*d`` when ``d > 0`` and ``d/w`` otherwise. A column without an active
        limit holds ``-inf``. Out-of-range differences give signed infinities, which the
        caller's finiteness check reports.

    Notes
    -----
    The method selects the active columns before the subtraction, so matching infinities
    cannot create NaN. When every column is active, the plain array expression gives the same
    elementwise values without the selection.
    """
    every_column = bool(np.all(active))
    if every_column:
        used_values, used_limit, used_factor, used_weight = values, limit, factor, weight
    else:
        used_values, used_limit = values[:, active], limit[active]
        used_factor, used_weight = factor[active], weight[active]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        difference = used_limit - used_values if is_lower else used_values - used_limit
        normalized = difference / used_factor
        weighted = normalized / used_weight
        np.multiply(normalized, used_weight, out=weighted, where=normalized > 0.0)
    if every_column:
        return weighted
    deficit = np.full(values.shape, -np.inf)
    deficit[:, active] = weighted
    return deficit


def _validate_factors_and_weights(
    normalization_factor: ArrayLike,
    weight: ArrayLike,
    weight_lower_limit: ArrayLike | None,
    weight_upper_limit: ArrayLike | None,
) -> None:
    """Validate the supplied factors and weights before they are repeated across columns.

    Parameters
    ----------
    normalization_factor : array_like
        Positive factors, or NaN for automatic factors.
    weight, weight_lower_limit, weight_upper_limit : array_like or None
        Positive finite weights; ``None`` skips a direction-specific weight.

    Returns
    -------
    None
        Return after all supplied factors and weights pass their value checks.
        No setting is changed or expanded to a measure-column count.

    Raises
    ------
    ValueError
        If a factor or a weight is invalid (see :func:`_validate_normalization_factor` and
        :func:`_validate_positive_weights`).
    """
    _validate_normalization_factor(normalization_factor)
    for name, value in (
        ("weight", weight),
        ("weight_lower_limit", weight_lower_limit),
        ("weight_upper_limit", weight_upper_limit),
    ):
        if value is not None:
            _validate_positive_weights(value, name)


def _deficit_settings(
    lower_limit: ArrayLike,
    upper_limit: ArrayLike,
    normalization_factor: ArrayLike,
    weight: ArrayLike,
    weight_lower_limit: ArrayLike | None,
    weight_upper_limit: ArrayLike | None,
    *,
    normalize_with_measure: bool,
    width: int | None,
) -> _DeficitSettings:
    """Validate and expand the settings of one measure-to-deficit conversion.

    The function expands every setting to one entry per measure column, replaces absent limits
    by infinities, and rejects restrictive infinite and reversed limits. Without
    ``normalize_with_measure``, it computes the automatic factors from the limits. The caller
    validates the factors and weights first, with :func:`_validate_factors_and_weights`.

    Parameters
    ----------
    lower_limit, upper_limit, normalization_factor, weight : array_like
        Settings as accepted by :func:`measure_to_deficit`.
    weight_lower_limit, weight_upper_limit : array_like or None
        Direction-specific weights overriding ``weight``.
    normalize_with_measure : bool
        Whether automatic factors may use observed statistics. Then they stay NaN until
        :meth:`_DeficitSettings.convert` sees the measures.
    width : int or None
        Measure column count. ``None`` infers it from the used settings. The width is the
        largest entry count of a setting with more than one entry, or one entry for every
        column when all settings are scalars.

    Returns
    -------
    _DeficitSettings
        Validated settings with ``width`` entries per array.

    Raises
    ------
    ValueError
        If a setting has another entry count or finite limits are reversed. Also if a lower
        limit is ``+inf`` or an upper limit is ``-inf``. The messages are those of
        :func:`measure_to_deficit`.

    Notes
    -----
    The checks run in the order of the former single conversion, so a call with several
    faults reports the same one. An automatic factor of a column depends only on that
    column's limits (:func:`measure_normalization_factor`), so computing it on one shared
    entry gives the value of every column.
    """
    named = (
        ("lower_limit", lower_limit),
        ("upper_limit", upper_limit),
        ("normalization_factor", normalization_factor),
        ("weight_lower_limit", weight if weight_lower_limit is None else weight_lower_limit),
        ("weight_upper_limit", weight if weight_upper_limit is None else weight_upper_limit),
    )
    vector_name = None
    size = width
    if width is None:
        sizes = [(name, as_float_array(value, name=name).size) for name, value in named]
        vector_sizes = [(name, count) for name, count in sizes if count != 1]
        if vector_sizes:
            vector_name = vector_sizes[0][0]
            size = max(count for _, count in vector_sizes)
    # expand_row can return a view of a caller array; owned copies keep later caller writes
    # from changing the prepared settings.
    rows = [
        expand_row(value, 1 if size is None else size, name=name).copy() for name, value in named
    ]
    lower, upper, factor, lower_weight, upper_weight = rows
    lower = np.where(np.isnan(lower), -np.inf, lower)
    upper = np.where(np.isnan(upper), np.inf, upper)
    if np.any(lower == np.inf) or np.any(upper == -np.inf):
        raise ValueError(
            "a lower limit of +inf or an upper limit of -inf admits no measure; use NaN or "
            "-inf for an absent lower limit and NaN or +inf for an absent upper limit"
        )
    if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
        raise ValueError("finite lower limits must not exceed upper limits")
    automatic = np.isnan(factor)
    if not normalize_with_measure and np.any(automatic):
        factor[automatic] = measure_normalization_factor(
            np.empty((0, int(np.count_nonzero(automatic)))),
            lower[automatic],
            upper[automatic],
        )
    return _DeficitSettings(
        lower,
        upper,
        factor,
        lower_weight,
        upper_weight,
        np.isfinite(lower),
        np.isfinite(upper),
        np.isnan(factor),
        None if width is None and vector_name is None else size,
        vector_name,
        normalize_with_measure,
    )


def finite_solver_residuals(
    measure_deficit: ArrayLike, deficit_weight: ArrayLike = 1.0
) -> FloatArray:
    """Adapt signed requirement deficits to finite solver inequality residuals.

    The function replaces negative infinity with -1 and positive infinity with +1, then
    applies the weights. It keeps ordinary finite deficits unchanged before weighting. This
    translation is solver data; retain the original deficits as engineering evidence.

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
    measure_deficit: ArrayLike,
    deficit_weight: ArrayLike = 1.0,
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
        Real signed deficits without NaN, with shape ``(n_samples, n_requirements)``.
        Non-positive rows are labeled good. Negative infinity denotes an automatically
        satisfied requirement. Positive infinity explicitly rejects the design in this
        requirement group.
    deficit_weight : array_like, default=1.0
        Positive finite scalar or one positive finite weight per requirement.
    score_good : callable or {"geometric-mean", "worst-case"}, optional
        Function, callable object, or rule name for satisfying rows (choice-name rule). None
        selects ``"geometric-mean"``: the negative weighted geometric mean of margins. A custom
        good scorer receives signed deficits with NaN at inactive requirements.
    score_bad : callable or {"euclidean-norm", "worst-case"}, optional
        Function, callable object, or rule name for violating rows (choice-name rule). None
        selects ``"euclidean-norm"``: the weighted Euclidean norm of violations. A custom bad
        scorer receives nonnegative violations with zero at inactive or satisfied requirements.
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
        are non-positive for good samples and positive for bad samples. Negative-infinity
        requirements are neutral: geometric weights are normalized over finite requirements
        per row, and every built-in good scorer returns -1 for all-inactive rows, including
        rows with no requirements. Geometric scores are invariant to common positive weight
        scaling; violation norms use absolute weights.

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
    positional arguments. When no options are supplied, the function calls the scorer with the
    two documented arguments. Inactive-requirement markers let a custom good scorer omit
    unconstrained requirements. Custom bad scorers receive only violations because satisfying
    margins must not offset a violated requirement. Labels remain determined by the original
    deficits.

    The default good score is ``-prod(|d_i| ** e_i)`` over the active requirements of a row,
    a negative weighted geometric mean of the margins ``|d_i|``. The exponents ``e_i`` are the
    active weights divided by their row sum, so they sum to one. A row with an active zero
    deficit scores zero: it lies on a requirement limit. The ``"worst-case"`` scorer returns the
    largest weighted active deficit of the row. It weights deficits with
    the sign rule of :func:`measure_to_deficit`: a positive deficit is multiplied by its weight
    and a non-positive margin is divided by it. A heavier requirement therefore looks closer to
    violation on both sides of its limit. For example, the satisfying margins ``[-0.5, -1]``
    with weights ``[2, 1]`` give the worst-case score ``max(-0.25, -1) = -0.25``. Multiplying a
    margin by its weight would make a heavier satisfied requirement look safer and could
    reverse the ranking of satisfying designs.
    """

    # Validate both scorer configurations and the supplied weights once, before any data branch.
    # Every scorer is then None, a callable, or a rule name of its group.
    score_good = _validate_scoring_configuration(score_good, score_good_options, "score_good")
    score_bad = _validate_scoring_configuration(score_bad, score_bad_options, "score_bad")
    _validate_positive_weights(deficit_weight, "deficit_weight")
    return _label_score(
        measure_deficit,
        deficit_weight,
        score_good,
        score_bad,
        score_good_options,
        score_bad_options,
    )


def deficit_labels(measure_deficit: ArrayLike) -> BoolArray:
    """Return the satisfaction label of each deficit row, without a score.

    A row is satisfied when every deficit is at or below zero. A row without requirements is
    satisfied. These are the labels of :func:`deficit_to_label_score`; the function only
    omits the score, so no weight or scorer takes part, and no scorer is called.

    Parameters
    ----------
    measure_deficit : array_like, shape (n_samples, n_requirements)
        Real signed deficits without NaN. Negative infinity marks an inactive requirement and
        positive infinity a rejection; both have the labels of their sign.

    Returns
    -------
    BoolArray, shape (n_samples,)
        True where every deficit of the row is at or below zero.

    Raises
    ------
    ValueError
        If the deficits are not a real two-dimensional matrix or contain NaN.

    Notes
    -----
    A caller that needs only labels saves the scoring arithmetic: the norm of the violating
    rows and the weighted geometric mean, with logarithms and exponentials, of the satisfying
    rows.
    """
    deficits = as_samples(measure_deficit, name="measure_deficit", finite=False)
    if np.any(np.isnan(deficits)):
        raise ValueError("deficits must not contain NaN")
    return np.asarray(np.all(deficits <= 0.0, axis=1), dtype=np.bool_)


def _label_score(
    measure_deficit: ArrayLike,
    deficit_weight: ArrayLike,
    score_good: ScoreFunction | str | None,
    score_bad: ScoreFunction | str | None,
    score_good_options: ScoreOptions,
    score_bad_options: ScoreOptions,
) -> tuple[BoolArray, FloatArray]:
    """Compute the labels and scores of :func:`deficit_to_label_score` for checked settings.

    The caller has checked the scorers and the weights: :func:`deficit_to_label_score`
    checks them on every call, and :class:`DeficitScoringPolicy` checks them once at
    construction. The worker still checks the deficits and the weight width.

    Parameters
    ----------
    measure_deficit : array_like, shape (n_samples, n_requirements)
        Real signed deficits without NaN.
    deficit_weight : array_like
        Checked positive finite scalar or one weight per requirement.
    score_good, score_bad : callable, str or None
        Checked scorers of the good and the bad rows.
    score_good_options, score_bad_options : sequence, mapping or None
        Checked extra scorer arguments.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Labels and scores, as :func:`deficit_to_label_score` returns them.

    Raises
    ------
    ValueError
        If the deficits contain NaN, the weight width does not match, or a score is not
        finite.
    """
    deficits = as_samples(measure_deficit, name="measure_deficit", finite=False).copy()
    if np.any(np.isnan(deficits)):
        raise ValueError("deficits must not contain NaN")
    rejected = np.any(deficits == np.inf, axis=1)
    worst = np.max(deficits, axis=1) if deficits.shape[1] else np.full(deficits.shape[0], -np.inf)
    label = np.asarray(worst <= 0.0, dtype=np.bool_)
    weights = expand_row(deficit_weight, deficits.shape[1], name="deficit_weight")
    deficits[deficits == -np.inf] = np.nan
    score = np.empty(deficits.shape[0], dtype=np.float64)
    score[rejected] = np.inf

    bad = ~label & ~rejected
    if np.any(bad):
        # The violations of the bad rows: zero at inactive or satisfied requirements.
        violated = np.where(np.isnan(deficits[bad]), 0.0, np.maximum(deficits[bad], 0.0))
        if score_bad is None or score_bad == "euclidean-norm":
            # The Euclidean norm uses hypot reductions.
            with np.errstate(over="ignore"):
                score[bad] = np.hypot.reduce(violated * weights, axis=1)
        elif callable(score_bad):
            score[bad] = _validate_custom_score(
                _invoke_score(score_bad, violated, weights, score_bad_options),
                int(np.sum(bad)),
            )
        else:
            # "worst-case": the largest sign-weighted deficit of the row. A violating
            # row always holds a positive deficit, so the maximum is a deficit times its weight.
            with np.errstate(over="ignore"):
                score[bad] = np.nanmax(_weighted_deficit(deficits[bad], weights), axis=1)

    if np.any(label):
        if score_good is None or score_good == "geometric-mean":
            good = deficits[label]
            active = ~np.isnan(good)
            active_weights = np.where(active, weights, 0.0)
            # Row-maximum scaling makes equal weights exactly one, independent of a common factor.
            maxima = np.max(active_weights, axis=1, initial=0.0)
            maxima[maxima == 0.0] = 1.0
            scaled_weights = active_weights / maxima[:, None]
            totals = np.sum(scaled_weights, axis=1)
            totals[totals == 0.0] = 1.0
            exponents = scaled_weights / totals[:, None]
            margins = np.where(active & (good != 0.0), np.abs(good), 1.0)
            score[label] = -np.exp(np.sum(exponents * np.log(margins), axis=1))
            score[np.flatnonzero(label)[np.any(active & (good == 0.0), axis=1)]] = 0.0
        elif callable(score_good):
            score[label] = _validate_custom_score(
                _invoke_score(score_good, deficits[label], weights, score_good_options),
                int(np.sum(label)),
            )
        else:
            # "worst-case": the largest sign-weighted active deficit of the row. A
            # satisfying margin is divided by its weight, so a heavier requirement scores
            # closer to its limit. Inactive NaN entries are ignored; all-inactive rows get -1.
            with np.errstate(over="ignore"):
                weighted_good = _weighted_deficit(deficits[label], weights)
                score[label] = np.max(
                    np.where(np.isnan(weighted_good), -np.inf, weighted_good),
                    axis=1,
                    initial=-np.inf,
                )
            score[label & np.all(np.isnan(deficits), axis=1)] = -1.0
    if np.any(~np.isfinite(score[~rejected])):
        raise ValueError("score calculation produced a nonfinite value")
    return label, score


def _weighted_deficit(deficit: FloatArray, weight: FloatArray) -> FloatArray:
    """Apply requirement weights with the sign rule of :func:`measure_to_deficit`.

    Multiply positive deficits by their weight and divide non-positive margins by it. NaN
    entries mark inactive requirements and stay NaN. A larger weight then moves both a violation
    and a satisfying margin toward larger values, so the weighted requirement always looks more
    restrictive. Multiplying a negative margin by the weight would invert that meaning.

    Parameters
    ----------
    deficit : numpy.ndarray, shape (n_samples, n_requirements)
        Signed real deficits with NaN at inactive requirements.
    weight : numpy.ndarray, shape (n_requirements,)
        Positive finite weights.

    Returns
    -------
    numpy.ndarray
        Weighted deficits with the input shape. An overflow gives an infinite entry; the caller
        reports it as a nonfinite score.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        weighted = deficit / weight
        np.multiply(deficit, weight, out=weighted, where=deficit > 0.0)
    return np.asarray(weighted, dtype=np.float64)


def _validate_custom_score(value: object, expected_size: int) -> FloatArray:
    """Convert a custom score result and require one finite value per selected sample.

    Parameters
    ----------
    value : array_like
        Raw result of a custom good or bad scorer, of any shape.
    expected_size : int
        Number of rows passed to the scorer.

    Returns
    -------
    numpy.ndarray
        Flattened finite ``float64`` scores with ``expected_size`` entries.

    Raises
    ------
    ValueError
        If the result is complex, has another entry count, or contains NaN or infinity.

    Notes
    -----
    Positive infinity is reserved for explicitly rejected rows, which never reach a custom
    scorer. A nonfinite custom score would therefore break the score ordering, so it raises.
    """
    result = as_float_array(value, name="custom score").reshape(-1)
    if result.size != expected_size or not np.all(np.isfinite(result)):
        raise ValueError("custom score must return one finite value per sample")
    return result


# Named scoring rules of each deficit group. The first name of a group is its default rule.
_SCORING_RULES = {
    "score_good": ("geometric-mean", "worst-case"),
    "score_bad": ("euclidean-norm", "worst-case"),
}


def _validate_scoring_configuration(
    scorer: ScoreFunction | str | None,
    options: ScoreOptions,
    name: str,
) -> ScoreFunction | str | None:
    """Validate one scorer and its options, even when no rows need that scorer.

    Parameters
    ----------
    scorer : callable, str, or None
        Custom scorer, a rule name of the group that ``name`` selects (matched under the
        choice-name rule of :mod:`designoptpy.core.choices`), or None for the default scorer.
    options : sequence, mapping, or None
        Extra scorer arguments.
    name : str
        Argument name used in errors, such as ``"score_good"``.

    Returns
    -------
    callable, str, or None
        The scorer: the same callable or None, or the canonical rule name.
        The scorer is not called and the supplied objects are not changed.

    Raises
    ------
    ValueError
        If ``scorer`` is not one of the accepted forms.
    TypeError
        If ``options`` is a string or another type that is neither a mapping nor a sequence.

    Notes
    -----
    Checking both configurations before selecting rows makes validity independent of the data.
    """
    if scorer is not None and not callable(scorer) and not isinstance(scorer, str):
        raise ValueError(f"{name} must be callable, None, or one of {_SCORING_RULES[name]}")
    if isinstance(scorer, str):
        scorer = parse_choice(scorer, _SCORING_RULES[name], name=name)
    if (
        options is not None
        and not isinstance(options, Mapping)
        and (not isinstance(options, Sequence) or isinstance(options, (str, bytes, bytearray)))
    ):
        raise TypeError(f"{name}_options must be a mapping, non-string sequence, or None")
    return scorer


def _validate_positive_weights(value: ArrayLike, name: str) -> None:
    """Reject invalid weights before repeating them across output columns.

    Parameters
    ----------
    value : array_like
        Weight scalar or vector of any shape.
    name : str
        Argument name used in errors.

    Returns
    -------
    None
        Return after every supplied weight is positive and finite. No values are changed.

    Raises
    ------
    ValueError
        If a weight is complex, NaN, infinite, zero, or negative.

    Notes
    -----
    Weights must lie in ``(0, +inf)``. A positive weight keeps the sign of every deficit, so it
    cannot turn a violation into a satisfied requirement. Checking the supplied values first
    also catches invalid weights when there are no columns.
    """
    weights = as_float_array(value, name=name)
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError(f"{name} must contain positive finite weights")


def _validate_normalization_factor(value: ArrayLike) -> None:
    """Validate explicit divisors and preserve NaN as a request for automatic normalization.

    Parameters
    ----------
    value : array_like
        Normalization factor scalar or vector of any shape.

    Returns
    -------
    None
        Return after each factor is positive and finite or NaN. No values are changed.

    Raises
    ------
    ValueError
        If a factor is complex, infinite, zero, or negative.

    Notes
    -----
    Each entry must lie in ``(0, +inf)`` or be NaN. A NaN entry asks
    :func:`measure_normalization_factor` to derive that factor.
    """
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

    If options are ``None``, the function adds no arguments. It expands dictionary-like
    mappings by keyword name and ordered sequences by position. The caller has already
    rejected other option types with :func:`_validate_scoring_configuration`.

    Parameters
    ----------
    function : callable
        Custom good or bad scorer.
    deficits : numpy.ndarray
        Deficit rows passed to the scorer, as documented in :func:`deficit_to_label_score`.
    weights : numpy.ndarray
        One positive finite weight per requirement.
    options : sequence, mapping or None
        Validated extra scorer arguments.

    Returns
    -------
    object
        Raw scorer result. :func:`_validate_custom_score` converts and checks it.
    """

    if options is None:
        return function(deficits, weights)
    if isinstance(options, Mapping):
        return function(deficits, weights, **dict(options))
    return function(deficits, weights, *options)


def requirement_space_labels(
    requirement_space: RequirementSpace | str,
    is_good_performance: ArrayLike,
    is_physically_feasible: ArrayLike,
) -> tuple[BoolArray, BoolArray]:
    """Combine performance and feasibility labels into acceptance and usefulness labels.

    The selected requirement space defines the Boolean combination of the two input labels.

    Parameters
    ----------
    requirement_space : RequirementSpace or str
        Combination convention, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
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
    TypeError
        If ``requirement_space`` is neither a :class:`RequirementSpace` member nor a string.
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
