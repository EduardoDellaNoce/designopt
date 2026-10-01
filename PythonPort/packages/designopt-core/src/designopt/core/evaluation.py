"""Design-requirement evaluation and scoring.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    as_float_array,
    as_samples,
    expand_row,
    read_only_array,
)

type Metadata = object


class RequirementSpace(StrEnum):
    """Definitions for combining performance and physical feasibility.

    The four spaces correspond to the toolbox's ``Omega0`` through
    ``Omega3`` conventions. Use :meth:`parse` to accept either enum members or
    their case-insensitive string values.
    """

    OMEGA_0 = "Omega0"
    OMEGA_1 = "Omega1"
    OMEGA_2 = "Omega2"
    OMEGA_3 = "Omega3"

    @classmethod
    def parse(cls, value: RequirementSpace | str) -> RequirementSpace:
        """Parse a requirement-space value without case sensitivity.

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


@dataclass(frozen=True, slots=True)
class DesignEvaluation:
    """Deficits computed for a batch of designs.

    Parameters
    ----------
    performance_deficit : array_like
        Sample-major performance deficits of shape
        ``(n_samples, n_performance_requirements)``.
    physical_feasibility_deficit : array_like
        Sample-major physical-feasibility deficits of shape
        ``(n_samples, n_feasibility_requirements)``. Its row count must match
        ``performance_deficit``.
    metadata : object, optional
        Caller-defined information associated with the evaluation.

    Notes
    -----
    Non-positive deficits satisfy their corresponding requirements. Negative
    infinity may represent an unbounded or automatically satisfied
    requirement; NaN and positive infinity are rejected. Arrays are copied
    into read-only ``float64`` snapshots.
    """

    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    metadata: Metadata | None = None

    def __post_init__(self) -> None:
        """Validate, normalize, and freeze the two deficit matrices."""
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
        if np.any(performance == np.inf) or np.any(physical == np.inf):
            raise ValueError("positive infinity is not a valid deficit")
        object.__setattr__(
            self,
            "performance_deficit",
            read_only_array(performance, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "physical_feasibility_deficit",
            read_only_array(physical, dtype=np.float64),
        )


class DesignEvaluator(Protocol):
    """Structural interface implemented by design evaluators."""

    def evaluate(self, design_sample: FloatArray) -> DesignEvaluation:
        """Evaluate a sample-major design array.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Design matrix with shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        DesignEvaluation
            Performance and physical-feasibility deficits for every row.
        """


class ScoreFunction(Protocol):
    """Structural interface for custom good/bad deficit scorers."""

    def __call__(
        self,
        deficits: FloatArray,
        weights: FloatArray,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Return one finite score per deficit row.

        Parameters
        ----------
        deficits : numpy.ndarray
            Deficit matrix for either the good or bad subset.
        weights : numpy.ndarray
            One positive weight per deficit column.
        *args, **kwargs : object
            User options forwarded by :func:`deficit_to_label_score`.

        Returns
        -------
        array_like
            One finite scalar score per input row.
        """


type ScoreOptions = Sequence[object] | Mapping[str, object] | None


def measure_normalization_factor(
    measure: object,
    lower_limit: object = -np.inf,
    upper_limit: object = 0.0,
    *,
    normalize_with_measure: bool = False,
) -> FloatArray:
    """Compute one stable normalization factor per measure column.

    Parameters
    ----------
    measure : array_like
        Observations with shape ``(n_samples, n_measures)``.
    lower_limit, upper_limit : array_like, optional
        Scalar or one value per measure. NaN is interpreted as an unbounded
        lower or upper limit, respectively.
    normalize_with_measure : bool, default=False
        Whether observed range and absolute mean may be used when neither
        limit supplies a usable scale.

    Returns
    -------
    numpy.ndarray
        Positive normalization factors with shape ``(n_measures,)``.

    Raises
    ------
    ValueError
        If the input shapes are incompatible or a finite lower limit exceeds
        its corresponding upper limit.

    Notes
    -----
    The fallback order is: finite limit span,
    absolute upper limit, absolute lower limit, optionally observed range and
    absolute mean, then one. Empty batches retain their declared measure width;
    observed-statistic fallbacks are skipped because no observations exist.
    """

    values = as_samples(measure, name="measure", finite=False)
    n_measure = values.shape[1]
    lower = expand_row(lower_limit, n_measure, name="lower_limit")
    upper = expand_row(upper_limit, n_measure, name="upper_limit")
    lower = np.where(np.isnan(lower), -np.inf, lower)
    upper = np.where(np.isnan(upper), np.inf, upper)
    if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
        raise ValueError("finite lower limits must not exceed upper limits")

    factor = upper - lower

    def unsuitable(candidate: FloatArray) -> BoolArray:
        """Mark non-finite or non-positive scale candidates.

        Parameters
        ----------
        candidate : numpy.ndarray
            Candidate normalization factors, normally one per measure column.

        Returns
        -------
        numpy.ndarray
            Boolean mask with the same shape as ``candidate``; true entries
            require another normalization fallback.
        """
        return (~np.isfinite(candidate)) | (candidate <= 0.0)

    mask = unsuitable(factor)
    factor[mask] = np.abs(upper[mask])
    mask = unsuitable(factor)
    factor[mask] = np.abs(lower[mask])
    if normalize_with_measure and values.shape[0]:
        with np.errstate(all="ignore"):
            observed_range = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
            observed_mean = np.abs(np.nanmean(values, axis=0))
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
    """Convert observed measures into normalized weighted deficits.

    Parameters
    ----------
    measure : array_like
        Finite observations of shape ``(n_samples, n_measures)``.
    lower_limit, upper_limit : array_like, optional
        Scalar or per-measure admissible limits. NaN denotes an absent limit.
    normalization_factor : array_like, optional
        Positive factor per measure. NaN entries are computed with
        :func:`measure_normalization_factor`.
    weight : array_like, default=1.0
        Common scalar or per-measure penalty weight used for both limits.
    weight_lower_limit, weight_upper_limit : array_like, optional
        Direction-specific weights overriding ``weight``.
    normalize_with_measure : bool, default=False
        Permit observed statistics when an automatic factor cannot be derived
        from the limits.

    Returns
    -------
    deficit : numpy.ndarray
        Weighted signed deficit matrix matching ``measure``. Positive entries
        violate at least one limit; non-positive entries satisfy both.
    normalization_factor : numpy.ndarray
        Factors actually used, with shape ``(n_measures,)``.

    Raises
    ------
    ValueError
        If measures are non-finite, shapes are incompatible, limits are
        reversed, factors are invalid, or weights are not positive and finite.

    Empty batches are valid and return an empty deficit matrix with the same
    column count plus one validated normalization factor per measure.
    """

    values = as_samples(measure, name="measure")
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
    lower_deficit = (lower - values) / factor
    upper_deficit = (values - upper) / factor
    lower_scale = np.where(lower_deficit > 0.0, lower_weight, 1.0 / lower_weight)
    upper_scale = np.where(upper_deficit > 0.0, upper_weight, 1.0 / upper_weight)
    return np.maximum(lower_deficit * lower_scale, upper_deficit * upper_scale), factor


def deficit_to_label_score(
    measure_deficit: object,
    deficit_weight: object = 1.0,
    *,
    score_good: ScoreFunction | str | None = None,
    score_bad: ScoreFunction | str | None = None,
    score_good_options: ScoreOptions = None,
    score_bad_options: ScoreOptions = None,
) -> tuple[BoolArray, FloatArray]:
    """Label and score designs from their requirement deficits.

    Parameters
    ----------
    measure_deficit : array_like
        Signed deficits with shape ``(n_samples, n_requirements)``.
        Non-positive rows are labeled good. Negative infinity denotes an
        automatically satisfied requirement.
    deficit_weight : array_like, default=1.0
        Positive scalar or one positive weight per requirement.
    score_good, score_bad : callable or {"worst-case", "max"}, optional
        Scoring rule for satisfying and violating rows. Without callbacks,
        good rows use a negative weighted geometric mean of margins and bad
        rows use the weighted Euclidean norm of violations.
    score_good_options, score_bad_options : sequence or mapping, optional
        Positional or keyword arguments forwarded to the matching callback.

    Returns
    -------
    label : numpy.ndarray
        Boolean vector of shape ``(n_samples,)``; true means every deficit is
        non-positive.
    score : numpy.ndarray
        One finite score per sample. Default scores are non-positive for good
        samples and positive for bad samples. Negative-infinity requirements
        are neutral: geometric weights are normalized over finite requirements
        per row, and every built-in good scorer returns -1 for all-inactive rows,
        including rows with no requirements. Geometric scores are invariant to
        common positive weight scaling; violation norms use absolute weights.

    Raises
    ------
    TypeError
        If callback options are neither a mapping, non-string sequence, nor
        ``None``.
    ValueError
        If deficits, weights, scoring modes, or callback results are invalid.

    Notes
    -----
    Callback options may be keyword mappings or ordered
    positional sequences. Existing two-argument callbacks remain unchanged.
    """

    deficits = as_samples(measure_deficit, name="measure_deficit", finite=False).copy()
    if np.any(np.isnan(deficits)) or np.any(deficits == np.inf):
        raise ValueError("deficits must not contain NaN or positive infinity")
    worst = np.max(deficits, axis=1) if deficits.shape[1] else np.full(deficits.shape[0], -np.inf)
    label = np.asarray(worst <= 0.0, dtype=np.bool_)
    weights = expand_row(deficit_weight, deficits.shape[1], name="deficit_weight")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("deficit weights must be positive finite values")
    deficits[deficits == -np.inf] = np.nan
    violated = np.where(np.isnan(deficits), 0.0, np.maximum(deficits, 0.0))
    score = np.empty(deficits.shape[0], dtype=np.float64)

    bad = ~label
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
    if np.any(~np.isfinite(score)):
        raise ValueError("score calculation produced a nonfinite value")
    return label, score


def _validate_custom_score(value: object, expected_size: int) -> FloatArray:
    """Coerce a custom scorer result to one finite value per selected sample."""
    result = as_float_array(value, name="custom score").reshape(-1)
    if result.size != expected_size or not np.all(np.isfinite(result)):
        raise ValueError("custom score must return one finite value per sample")
    return result


def _invoke_score(
    function: ScoreFunction,
    deficits: FloatArray,
    weights: FloatArray,
    options: ScoreOptions,
) -> object:
    """Invoke a custom score with positional or keyword option payloads.

    ``None`` adds no arguments, mappings are expanded as keyword arguments,
    and non-string sequences are expanded as positional arguments.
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
    """Convert performance and feasibility labels to requirement-space labels.

    Parameters
    ----------
    requirement_space : RequirementSpace or str
        Combination convention, accepted case-insensitively.
    is_good_performance, is_physically_feasible : array_like of bool
        Equally shaped Boolean labels.

    Returns
    -------
    is_acceptable, is_useful : numpy.ndarray
        Boolean arrays with the input shape. Their definitions are: ``Omega0``
        uses ``(good, true)``, ``Omega1`` uses ``(good & feasible, true)``,
        ``Omega2`` uses ``(good, feasible)``, and ``Omega3`` uses
        ``(good | ~feasible, feasible)``.

    Raises
    ------
    ValueError
        If labels are not equally shaped Boolean arrays or the requirement
        space is unknown.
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
