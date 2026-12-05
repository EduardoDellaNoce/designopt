# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Requirement deficits, satisfaction labels, and ranking scores.

A measure is a quantity that an evaluator computes for a design, such as a stress or a mass. A
requirement puts a lower limit, an upper limit, or both on one measure. A deficit is the signed
amount by which a design misses a requirement: a nonpositive deficit satisfies the requirement
and a positive deficit violates it. The margin of a satisfied requirement is the absolute value
of its deficit. Every DesignOptPy evaluator returns deficits, and :func:`coerce_evaluation`
converts each supported result form to one :class:`DesignEvaluation`.

Infinite deficits are signals. ``-inf`` marks an inactive requirement, which is always
satisfied, for example a requirement without an active limit. ``+inf`` marks a design that the
model rejected, for example after a failed analysis (:attr:`DesignEvaluation.model_rejected`).
A NaN deficit is malformed data and raises ``ValueError``.

Normalization makes measures with different units comparable. :func:`measure_to_deficit`
divides each limit difference by a positive normalization factor of its measure:
``(lower_limit - measure) / factor`` for a lower limit and ``(measure - upper_limit) / factor``
for an upper limit. :func:`measure_normalization_factor` gives the automatic factor.

Weighting sets the importance of a requirement. A positive weight ``w`` changes a normalized
difference ``d`` to ``w*d`` if ``d > 0``, and to ``d/w`` otherwise. A heavier requirement then
looks more restrictive on both sides of its limit: its violations grow and its margins shrink
toward zero. Multiplying a margin by the weight would instead make a heavier satisfied
requirement look safer. A positive weight keeps the sign of every deficit, so weights change
rankings and the controlling limit, but not labels. For example, ``d = -2`` and ``d = 2`` with
``w = 2`` become ``-1`` and ``4``. With two active limits, the deficit is the larger weighted
difference.

A label tells whether a row of deficits satisfies every requirement of its group. A score ranks
the rows: nonpositive for a satisfying row and positive for a violating row, so a smaller score
is better. :func:`deficit_to_label_score` provides these built-in scoring rules:

- ``"geometric-mean"`` (satisfying rows): ``-prod(|d_i| ** e_i)`` over the active requirements
  of the row, a negative weighted geometric mean of the margins. The exponents ``e_i`` are the
  active weights divided by their row sum, so a common factor of all weights has no effect. A
  zero deficit gives a score of zero: the design lies on a limit.
- ``"euclidean-norm"`` (violating rows): the Euclidean norm of the weighted violations.
  Satisfied requirements add nothing, so a margin cannot offset a violation.
- ``"worst-case"`` (both): the largest weighted active deficit, with the weight rule above.

Inactive requirements do not take part in a score. A rejected row scores ``+inf``.

The functions use the plain formulas above in double precision, for ordinary engineering
magnitudes. They do not rescale differences that leave the ``float64`` range. A deficit,
weighted solver residual, or score that is not finite for finite inputs raises a
``ValueError`` that names the quantity.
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
    """Rule that combines performance and physical feasibility labels.

    Each requirement space ``Omega0`` to ``Omega3`` gives two labels, from the labels ``good``
    (performance) and ``feasible`` (physical feasibility):

    ========  ==========================  ============
    Member    Acceptable                  Useful
    ========  ==========================  ============
    OMEGA_0   ``good``                    always True
    OMEGA_1   ``good & feasible``         always True
    OMEGA_2   ``good``                    ``feasible``
    OMEGA_3   ``good | ~feasible``        ``feasible``
    ========  ==========================  ============

    :func:`requirement_space_labels` applies the rule.
    """

    OMEGA_0 = "Omega0"
    OMEGA_1 = "Omega1"
    OMEGA_2 = "Omega2"
    OMEGA_3 = "Omega3"

    @classmethod
    def parse(cls, value: RequirementSpace | str) -> RequirementSpace:
        """Return the member for a member or its name.

        Parameters
        ----------
        value : RequirementSpace or str
            Member, or one of ``"Omega0"`` to ``"Omega3"`` under the choice-name rule of
            :mod:`designoptpy.core.choices`.

        Returns
        -------
        RequirementSpace
            The matching member.

        Raises
        ------
        TypeError
            If ``value`` is neither a member nor a string.
        ValueError
            If ``value`` names no requirement space.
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
    """Performance and physical feasibility deficits, one design per row.

    The deficit matrices are stored as read-only ``float64`` snapshots
    (see :mod:`designoptpy.core.arrays`). The module docstring defines deficits and their infinite
    values.

    Parameters
    ----------
    performance_deficit : array_like
        Real matrix of shape ``(n_samples, n_performance_requirements)``.
    physical_feasibility_deficit : array_like
        Real matrix of shape ``(n_samples, n_feasibility_requirements)``, with the row count of
        ``performance_deficit``.
    metadata : object, default=None
        Caller information, kept as the same object without inspection or copy. Equality requires
        the same object.

    Raises
    ------
    ValueError
        If a deficit matrix is not real and two-dimensional, the row counts differ, or a deficit
        is NaN.
    """

    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    metadata: Metadata | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Validate the deficit matrices and store them as snapshots."""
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
        """Boolean vector of shape ``(n_samples,)``: True for a row with a deficit of ``+inf``.

        A finite positive deficit violates a requirement but is not a rejection.
        :func:`measure_to_deficit` states which measures give ``+inf``.
        """
        return np.any(self.performance_deficit == np.inf, axis=1) | np.any(
            self.physical_feasibility_deficit == np.inf, axis=1
        )


@runtime_checkable
class DesignEvaluator(Protocol):
    """Interface of an object that evaluates designs.

    A class satisfies this protocol if it has a matching ``evaluate`` method; it does not need to
    inherit from it. ``isinstance(value, DesignEvaluator)`` checks only that ``value`` has an
    ``evaluate`` attribute, not its signature or result.
    """

    def evaluate(self, design_sample: FloatArray, /) -> EvaluationResponse:
        """Evaluate a design matrix with one design per row.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Design matrix of shape ``(n_samples, n_dimensions)``, passed by position.

        Returns
        -------
        EvaluationResponse
            Performance and physical feasibility deficits of every row, in a form that
            :func:`coerce_evaluation` accepts.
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

    An evaluator function and an ``evaluate`` method can return one of three forms:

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
        Signed infinities stay.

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
    A bare array is rejected because it does not state which deficit group it holds. A measure
    result is rejected because raw measures are not deficits: their signs and scores would be wrong.
    The object form requires all three attribute names, so a misspelled attribute raises an error
    instead of being ignored.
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
    """Interface of a custom scorer that gives one finite score per deficit row."""

    def __call__(
        self,
        deficits: FloatArray,
        weights: FloatArray,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Return one finite ranking score per deficit row.

        Parameters
        ----------
        deficits : numpy.ndarray
            For satisfying rows, signed deficits with NaN at inactive requirements. For violating
            rows, nonnegative violations with zero at inactive or satisfied requirements. Rejected
            rows never reach a custom scorer.
        weights : numpy.ndarray
            One positive finite weight per deficit column.
        *args, **kwargs : object
            The scorer options of :func:`deficit_to_label_score`: a sequence gives positional
            arguments and a mapping gives keyword arguments.

        Returns
        -------
        array_like
            One finite score per input row.
        """


type ScoreOptions = Sequence[object] | Mapping[str, object] | None


@dataclass(frozen=True, slots=True, eq=False)
class DeficitConversionPolicy(ImmutableArrayRecord):
    """Reusable, validated settings of :func:`measure_to_deficit`.

    The policy validates and prepares its settings once, at construction, so :meth:`convert` checks
    only the measures. Each conversion gives the deficits and factors of :func:`measure_to_deficit`
    with the same settings. A scalar setting applies to every measure column; settings with more
    than one entry must have equal entry counts. To keep later batches on the scale of a reference
    batch, create a policy with the factors that the reference conversion returned.

    Parameters
    ----------
    lower_limit : array_like, default=-inf
        Scalar or per-measure lower limits. NaN or ``-inf`` means no lower limit.
    upper_limit : array_like, default=0.0
        Scalar or per-measure upper limits. NaN or ``+inf`` means no upper limit.
    normalization_factor : array_like, default=NaN
        Positive finite divisors. NaN selects the automatic factor of
        :func:`measure_normalization_factor`.
    weight : array_like, default=1.0
        Positive finite weights of both limits (see the module docstring for the weight rule).
    weight_lower_limit, weight_upper_limit : array_like or None, default=None
        Weights of one limit direction. None uses ``weight``.
    normalize_with_measure : bool, default=False
        True lets automatic factors use statistics of each converted batch, so batches can get
        different scales.
    reject_positive_infinity : bool, default=False
        True gives a deficit of ``+inf`` to every measure of ``+inf``, whatever the limits. Use it
        when ``+inf`` marks a design that the model rejected.

    Raises
    ------
    TypeError
        If ``normalize_with_measure`` or ``reject_positive_infinity`` is not Boolean.
    ValueError
        If finite limits are reversed, a lower limit is ``+inf``, or an upper limit is ``-inf``.
        Also if two settings with more than one entry have different entry counts, a factor is
        invalid, or a weight is not positive and finite. The messages are those of
        :func:`measure_to_deficit`.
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
        """Validate the settings and prepare them for :meth:`convert`."""
        if not isinstance(self.normalize_with_measure, bool):
            raise TypeError("normalize_with_measure must be boolean")
        if not isinstance(self.reject_positive_infinity, bool):
            raise TypeError("reject_positive_infinity must be boolean")
        # Reversed limits are reported before invalid factors and weights.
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
            Real matrix without NaN, of shape ``(n_samples, n_measures)``.

        Returns
        -------
        deficit, normalization_factor : numpy.ndarray
            Weighted deficits with the measure shape, and one positive finite factor per measure
            column.

        Raises
        ------
        ValueError
            If the measures are not a real matrix or contain NaN, a setting with more than one entry
            does not have one entry per measure column, or a deficit is not representable. The
            messages are those of :func:`measure_to_deficit`.
        """
        values = as_samples(measure, name="measure", finite=False)
        if np.any(np.isnan(values)):
            raise ValueError("measure must not contain NaN")
        return self._settings.convert(
            values, reject_positive_infinity=self.reject_positive_infinity
        )


@dataclass(frozen=True, slots=True, eq=False)
class DeficitScoringPolicy(ImmutableArrayRecord):
    """Reusable, validated settings of :func:`deficit_to_label_score`.

    The scorers change only the ranking, never the labels.

    Parameters
    ----------
    deficit_weight : array_like, default=1.0
        Positive finite scalar or per-requirement ranking weights.
    score_good : callable or str or None, default=None
        Scorer of satisfying rows: a :class:`ScoreFunction`, or ``"geometric-mean"`` or
        ``"worst-case"`` under the choice-name rule of :mod:`designoptpy.core.choices`. None
        selects ``"geometric-mean"``. The module docstring defines the rules.
    score_bad : callable or str or None, default=None
        Scorer of violating rows: a :class:`ScoreFunction`, or ``"euclidean-norm"`` or
        ``"worst-case"``. None selects ``"euclidean-norm"``.
    score_good_options, score_bad_options : sequence or mapping or None, default=None
        Extra arguments of the matching custom scorer, stored as snapshots. A sequence gives
        positional arguments and a mapping gives keyword arguments. None adds no arguments. A
        built-in rule takes no options.

    Raises
    ------
    TypeError
        If scorer options are neither a mapping, a non-string sequence, nor None.
    ValueError
        If a scorer is neither callable, None, nor a rule name of its group, options are given
        for a scorer that is not callable, or a weight is not positive and finite.
    """

    deficit_weight: ArrayLike = 1.0
    score_good: ScoreFunction | str | None = None
    score_bad: ScoreFunction | str | None = None
    score_good_options: ScoreOptions = None
    score_bad_options: ScoreOptions = None

    def __post_init__(self) -> None:
        """Validate the scorers and the weights, and store the settings as snapshots."""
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
        """Return the labels and scores of deficit rows with this policy.

        Parameters
        ----------
        measure_deficit : array_like
            Real deficits without NaN, of shape ``(n_samples, n_requirements)``.

        Returns
        -------
        label, score : numpy.ndarray
            As returned by :func:`deficit_to_label_score`.

        Raises
        ------
        ValueError
            If the deficits are invalid, ``deficit_weight`` does not have one entry per requirement,
            or a score is not finite.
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
    """Return one positive automatic normalization factor per measure column.

    Each factor is the first usable scale of this list. A usable scale is finite and positive.

    1. The span ``upper_limit - lower_limit``.
    2. The absolute upper limit.
    3. The absolute lower limit.
    4. With ``normalize_with_measure``, the range of the finite observations.
    5. With ``normalize_with_measure``, the absolute mean of the finite observations.
    6. One.

    Parameters
    ----------
    measure : array_like
        Real observations of shape ``(n_samples, n_measures)``. NaN and infinite entries do not
        affect the factors. An empty batch uses no observation statistics.
    lower_limit : array_like, default=-inf
        Scalar or per-measure lower limits. NaN means no lower limit.
    upper_limit : array_like, default=0.0
        Scalar or per-measure upper limits. NaN means no upper limit.
    normalize_with_measure : bool, default=False
        True allows the observation statistics (steps 4 and 5).

    Returns
    -------
    numpy.ndarray
        Positive finite factors of shape ``(n_measures,)``.

    Raises
    ------
    ValueError
        If the shapes are incompatible or a finite lower limit exceeds its upper limit.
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
        """Return True where a candidate factor is not finite and positive."""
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

    The module docstring gives the normalization and weight rules. A per-measure setting applies to
    every sample row.

    Parameters
    ----------
    measure : array_like
        Real observations without NaN, of shape ``(n_samples, n_measures)``. An empty batch is
        valid. Negative infinity satisfies an upper-only requirement; a finite lower limit
        rejects it. Positive infinity satisfies a lower-only requirement unless
        ``reject_positive_infinity`` is True; a finite upper limit rejects it.
    lower_limit : array_like, default=-inf
        Scalar or per-measure lower limits. NaN or ``-inf`` means no lower limit.
    upper_limit : array_like, default=0.0
        Scalar or per-measure upper limits. NaN or ``+inf`` means no upper limit.
    normalization_factor : array_like, default=NaN
        Positive finite factor per measure. NaN selects the automatic factor of
        :func:`measure_normalization_factor`.
    weight : array_like, default=1.0
        Positive finite scalar or per-measure weight of both limits.
    weight_lower_limit, weight_upper_limit : array_like or None, default=None
        Weights of one limit direction. None uses ``weight``.
    normalize_with_measure : bool, default=False
        True lets automatic factors use statistics of the observed measures.
    reject_positive_infinity : bool, default=False
        True gives a deficit of ``+inf`` to every measure of ``+inf``, whatever the limits of its
        column. False treats ``+inf`` like any other measure value.

    Returns
    -------
    deficit : numpy.ndarray
        Weighted deficits with the shape of ``measure``. A column without an active limit holds
        ``-inf``.
    normalization_factor : numpy.ndarray
        Factors used, of shape ``(n_measures,)``.

    Raises
    ------
    TypeError
        If ``normalize_with_measure`` or ``reject_positive_infinity`` is not Boolean.
    ValueError
        If the measures contain NaN, the shapes are incompatible, or finite limits are reversed.
        Also if a lower limit is ``+inf`` or an upper limit is ``-inf``, a factor is invalid, or
        a weight is not positive and finite. Also if the deficit of a finite measure with an
        active limit is not finite.

    Notes
    -----
    A lower limit of ``+inf`` or an upper limit of ``-inf`` admits no measure. It is a
    configuration error, not a model result, so it raises instead of marking every design as
    rejected (:attr:`DesignEvaluation.model_rejected`).

    By default, the limits alone decide the deficit of an infinite measure, so ``+inf`` satisfies
    a lower-only limit. A model can also return ``+inf`` to signal that it rejected a design, for
    example after a failed analysis. That signal must reject the design in every column, including
    columns without an upper limit. ``reject_positive_infinity=True`` applies this rule.
    """

    if not isinstance(normalize_with_measure, bool):
        raise TypeError("normalize_with_measure must be boolean")
    if not isinstance(reject_positive_infinity, bool):
        raise TypeError("reject_positive_infinity must be boolean")
    # Validate the supplied factors and weights first, before the measures.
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
    """Validated settings of one measure-to-deficit conversion, built by :func:`_deficit_settings`.

    Each array has ``width`` entries, or one entry for every column when ``width`` is None.

    Attributes
    ----------
    lower, upper : numpy.ndarray
        Limits, with ``-inf`` for no lower limit and ``+inf`` for no upper limit.
    factor : numpy.ndarray
        Positive normalization factors. NaN marks an automatic factor that needs the observed
        measures, which occurs only with ``normalize_with_measure``.
    lower_weight, upper_weight : numpy.ndarray
        Positive finite weights of the lower and upper limits.
    active_lower, active_upper : numpy.ndarray
        Boolean masks of the finite (active) lower and upper limits.
    automatic : numpy.ndarray
        Boolean mask of the NaN entries of ``factor``.
    width : int or None
        Required measure column count, or None when every setting is a scalar.
    vector_name : str or None
        Name of the first setting with more than one entry, when ``width`` was inferred. A batch
        with another column count raises the error of that setting. None when the caller gave
        the width, because :func:`_deficit_settings` then checked it.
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
            True gives a deficit of ``+inf`` to every measure of ``+inf``.

        Returns
        -------
        deficit, normalization_factor : numpy.ndarray
            Weighted deficits with the shape of ``values``, and a new array of the factors used.

        Raises
        ------
        ValueError
            If ``n_measures`` differs from ``width``, or the deficit of a finite measure with an
            active limit is not a finite ``float64``.

        Notes
        -----
        A limit direction without an active limit gives ``-inf`` in every column. ``-inf`` is
        the identity of :func:`numpy.maximum`, so the method skips that direction. The default
        upper-only limits therefore compute one direction only.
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
    """Normalize and weight the limit differences of one direction.

    Parameters
    ----------
    values : numpy.ndarray
        Real measure matrix without NaN, of shape ``(n_samples, n_measures)``.
    limit, factor, weight : numpy.ndarray
        Limits, positive finite factors, and positive finite weights of this direction, one
        entry per measure column.
    active : numpy.ndarray
        Boolean mask of the columns with a finite limit in this direction.
    is_lower : bool
        True for the lower direction (``limit - values``), False for the upper direction
        (``values - limit``).

    Returns
    -------
    numpy.ndarray
        Weighted normalized differences with the shape of ``values``. A column without an active
        limit holds ``-inf``. An overflow gives a signed infinity, which the caller reports.

    Notes
    -----
    Inactive columns are removed before the subtraction, so equal infinities cannot give NaN.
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
    """Validate the supplied factors and weights before they are expanded to the columns.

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
    """Validate the settings of :func:`measure_to_deficit` and expand them to the measure columns.

    The function replaces absent limits by infinities and rejects restrictive infinite and reversed
    limits. Without ``normalize_with_measure``, it computes the automatic factors from the limits,
    because they then depend on the limits only. The caller validates the factors and weights first,
    with :func:`_validate_factors_and_weights`.

    Parameters
    ----------
    lower_limit, upper_limit, normalization_factor, weight : array_like
        Settings as accepted by :func:`measure_to_deficit`.
    weight_lower_limit, weight_upper_limit : array_like or None
        Weights of one limit direction. None uses ``weight``.
    normalize_with_measure : bool
        Whether automatic factors may use observed statistics. Then they stay NaN until
        :meth:`_DeficitSettings.convert` sees the measures.
    width : int or None
        Measure column count. None infers it: the largest entry count of a setting with more
        than one entry, or one entry for every column when all settings are scalars.

    Returns
    -------
    _DeficitSettings
        Validated settings with ``width`` entries per array.

    Raises
    ------
    ValueError
        If a setting has another entry count, finite limits are reversed, a lower limit is
        ``+inf``, or an upper limit is ``-inf``.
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
    """Convert signed deficits to finite, weighted inequality residuals for a solver.

    A solver needs finite residuals. The function replaces ``-inf`` with -1 and ``+inf`` with +1,
    keeps finite deficits, and multiplies the result by the weights. The residuals are solver data
    only; keep the original deficits as the engineering result.

    Parameters
    ----------
    measure_deficit : array_like, shape (n_samples, n_requirements)
        Real deficits without NaN. A residual at or below zero satisfies its inequality.
    deficit_weight : array_like, default=1.0
        Positive finite scalar or one weight per requirement.

    Returns
    -------
    numpy.ndarray
        Finite weighted residuals with the input shape, also for empty batches and groups
        without columns.

    Raises
    ------
    ValueError
        If the deficits contain NaN, a weight is invalid, or a weighted residual overflows.

    Notes
    -----
    The residuals do not decide final feasibility. A solver adapter must add a rejection
    inequality, +1 for a rejected design and -1 otherwise, which is independent of the weights.
    It must also check each returned design against the original evaluation, because a solver
    tolerance can accept a small positive residual or a finite objective placeholder.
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
    """Return the satisfaction label and the ranking score of each deficit row.

    The module docstring defines labels, scores, and the built-in scoring rules.

    Parameters
    ----------
    measure_deficit : array_like
        Real deficits without NaN, of shape ``(n_samples, n_requirements)``.
    deficit_weight : array_like, default=1.0
        Positive finite scalar or one weight per requirement.
    score_good : callable or {"geometric-mean", "worst-case"} or None, default=None
        Scorer of satisfying rows, a :class:`ScoreFunction` or a rule name under the choice-name
        rule of :mod:`designoptpy.core.choices`. None selects ``"geometric-mean"``.
    score_bad : callable or {"euclidean-norm", "worst-case"} or None, default=None
        Scorer of violating rows. None selects ``"euclidean-norm"``.
    score_good_options, score_bad_options : sequence or mapping or None, default=None
        Extra arguments of the matching custom scorer. A sequence gives positional arguments and
        a mapping gives keyword arguments. None adds no arguments. A built-in rule takes no
        options.

    Returns
    -------
    label : numpy.ndarray
        Boolean vector of shape ``(n_samples,)``. True means that every deficit of the row is at
        or below zero, including a row without requirements.
    score : numpy.ndarray
        One score per row. A rejected row scores ``+inf``. Other scores are finite. Built-in
        scores are nonpositive for satisfying rows and positive for violating rows. A satisfying
        row without active requirements scores -1 with a built-in rule.

    Raises
    ------
    TypeError
        If scorer options are neither a mapping, a non-string sequence, nor None.
    ValueError
        If the deficits, the weights, a scorer, or a custom score is invalid, or if options are
        given for a scorer that is not callable.

    Notes
    -----
    A custom scorer of satisfying rows receives NaN at inactive requirements, so that it can skip
    them. A custom scorer of violating rows receives only the violations, so that a margin cannot
    offset a violated requirement. The labels always come from the original deficits.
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

    The labels equal those of :func:`deficit_to_label_score`. Use this function when only the
    labels are needed: it skips the weights, the scorers, and their arithmetic.

    Parameters
    ----------
    measure_deficit : array_like, shape (n_samples, n_requirements)
        Real deficits without NaN.

    Returns
    -------
    BoolArray, shape (n_samples,)
        True where every deficit of the row is at or below zero. A row without requirements is
        True.

    Raises
    ------
    ValueError
        If the deficits are not a real two-dimensional matrix or contain NaN.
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
    """Compute the labels and scores of :func:`deficit_to_label_score` with checked scorers.

    The caller has checked the scorers, their options, and the weight values. This function still
    checks the deficits and the weight count.

    Parameters
    ----------
    measure_deficit : array_like, shape (n_samples, n_requirements)
        Real deficits without NaN.
    deficit_weight : array_like
        Positive finite scalar or one weight per requirement.
    score_good, score_bad : callable or str or None
        Checked scorers of the satisfying and the violating rows.
    score_good_options, score_bad_options : sequence or mapping or None
        Checked extra scorer arguments.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Labels and scores, as :func:`deficit_to_label_score` returns them.

    Raises
    ------
    ValueError
        If the deficits contain NaN, the weight count does not match, or a score is not finite.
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
    """Apply the weight rule of the module docstring to deficits; NaN entries stay NaN.

    Parameters
    ----------
    deficit : numpy.ndarray, shape (n_samples, n_requirements)
        Signed deficits with NaN at inactive requirements.
    weight : numpy.ndarray, shape (n_requirements,)
        Positive finite weights.

    Returns
    -------
    numpy.ndarray
        Weighted deficits with the input shape. An overflow gives an infinite entry, which the
        caller reports as a nonfinite score.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        weighted = deficit / weight
        np.multiply(deficit, weight, out=weighted, where=deficit > 0.0)
    return np.asarray(weighted, dtype=np.float64)


def _validate_custom_score(value: object, expected_size: int) -> FloatArray:
    """Convert a custom score result to one finite value per row.

    Parameters
    ----------
    value : array_like
        Result of a custom scorer, of any shape.
    expected_size : int
        Number of rows passed to the scorer.

    Returns
    -------
    numpy.ndarray
        Flattened ``float64`` scores with ``expected_size`` entries.

    Raises
    ------
    ValueError
        If the result is complex, has another entry count, or holds NaN or infinity.

    Notes
    -----
    ``+inf`` is the score of a rejected row, which never reaches a custom scorer. A nonfinite custom
    score would mix with that signal, so it raises.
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
    """Validate one scorer and its options, also when no row needs that scorer.

    Checking both configurations before the rows are split makes the errors independent of the
    data.

    Parameters
    ----------
    scorer : callable or str or None
        Custom scorer, a rule name of the group that ``name`` selects, or None.
    options : sequence or mapping or None
        Extra scorer arguments.
    name : str
        ``"score_good"`` or ``"score_bad"``; also used in errors.

    Returns
    -------
    callable or str or None
        The same callable or None, or the canonical rule name.

    Raises
    ------
    ValueError
        If ``scorer`` is not callable, None, or a rule name of its group, or if ``options`` is
        not None and ``scorer`` is not callable.
    TypeError
        If ``options`` is a string or neither a mapping nor a sequence.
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
    if options is not None and not callable(scorer):
        # A built-in rule has no extra arguments, so options would be silently ignored.
        raise ValueError(f"{name}_options requires a callable {name}; built-in rules take none")
    return scorer


def _validate_positive_weights(value: ArrayLike, name: str) -> None:
    """Raise ``ValueError`` unless every weight is finite and positive.

    The check runs on the supplied values, so it also catches an invalid weight of a group without
    columns.
    """
    weights = as_float_array(value, name=name)
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError(f"{name} must contain positive finite weights")


def _validate_normalization_factor(value: ArrayLike) -> None:
    """Raise ``ValueError`` unless every factor is finite and positive, or NaN (automatic)."""
    factors = as_float_array(value, name="normalization_factor")
    if np.any(np.isinf(factors)) or np.any(np.isfinite(factors) & (factors <= 0.0)):
        raise ValueError("normalization_factor must contain positive finite values or NaN")


def _invoke_score(
    function: ScoreFunction,
    deficits: FloatArray,
    weights: FloatArray,
    options: ScoreOptions,
) -> object:
    """Call a custom scorer with its options as positional or keyword arguments.

    Parameters
    ----------
    function : ScoreFunction
        Custom scorer.
    deficits : numpy.ndarray
        Deficit rows, as described in :class:`ScoreFunction`.
    weights : numpy.ndarray
        One positive finite weight per requirement.
    options : sequence or mapping or None
        Validated extra arguments. None adds no arguments.

    Returns
    -------
    object
        Raw scorer result, for :func:`_validate_custom_score`.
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
    """Combine performance and physical feasibility labels into acceptable and useful labels.

    Parameters
    ----------
    requirement_space : RequirementSpace or str
        The combination rule (see :class:`RequirementSpace`), under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    is_good_performance, is_physically_feasible : array_like of bool
        Boolean labels of equal shape.

    Returns
    -------
    is_acceptable, is_useful : numpy.ndarray
        New Boolean arrays with the input shape.

    Raises
    ------
    TypeError
        If ``requirement_space`` is neither a :class:`RequirementSpace` member nor a string.
    ValueError
        If the labels are not Boolean arrays of equal shape, or the requirement space is unknown.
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
