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

from designopt.core._arrays import (
    BoolArray,
    FloatArray,
    as_samples,
    expand_row,
    read_only_array,
)

type Metadata = object


class RequirementSpace(StrEnum):
    """Supported requirement-space label definitions."""

    OMEGA_0 = "Omega0"
    OMEGA_1 = "Omega1"
    OMEGA_2 = "Omega2"
    OMEGA_3 = "Omega3"

    @classmethod
    def parse(cls, value: RequirementSpace | str) -> RequirementSpace:
        """Parse a requirement-space value without case sensitivity."""

        if isinstance(value, cls):
            return value
        for member in cls:
            if member.value.casefold() == value.casefold():
                return member
        raise ValueError(f"unknown requirement-space type {value!r}")


@dataclass(frozen=True, slots=True)
class DesignEvaluation:
    """Deficits computed for a batch of designs."""

    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    metadata: Metadata | None = None

    def __post_init__(self) -> None:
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
    """Protocol implemented by objects that evaluate design samples."""

    def evaluate(self, design_sample: FloatArray) -> DesignEvaluation:
        """Evaluate a sample-major design array."""


class ScoreFunction(Protocol):
    """Custom good/bad deficit scoring callback."""

    def __call__(
        self,
        deficits: FloatArray,
        weights: FloatArray,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Return one finite score per row."""


type ScoreOptions = Sequence[object] | Mapping[str, object] | None


def measure_normalization_factor(
    measure: object,
    lower_limit: object = -np.inf,
    upper_limit: object = 0.0,
    *,
    normalize_with_measure: bool = False,
) -> FloatArray:
    """Compute one stable normalization factor per measure column.

    The fallback order is: limit span, absolute upper
    limit, absolute lower limit, optionally observed range and absolute mean,
    then one.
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
        return (~np.isfinite(candidate)) | (candidate <= 0.0)

    mask = unsuitable(factor)
    factor[mask] = np.abs(upper[mask])
    mask = unsuitable(factor)
    factor[mask] = np.abs(lower[mask])
    if normalize_with_measure:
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
    """Convert observed measures into normalized weighted deficits."""

    values = as_samples(measure, name="measure")
    if values.size == 0:
        return np.empty(values.shape, dtype=np.float64), np.empty(0, dtype=np.float64)
    n_measure = values.shape[1]
    lower = expand_row(lower_limit, n_measure, name="lower_limit")
    upper = expand_row(upper_limit, n_measure, name="upper_limit")
    factor = expand_row(normalization_factor, n_measure, name="normalization_factor")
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
    violated = np.maximum(deficits, 0.0)
    score = np.empty(deficits.shape[0], dtype=np.float64)

    bad = ~label
    if np.any(bad):
        if score_bad is None:
            with np.errstate(invalid="ignore"):
                score[bad] = np.sqrt(np.nansum((violated[bad] * weights) ** 2, axis=1))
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
            exponents = weights / np.sum(weights)
            with np.errstate(invalid="ignore"):
                score[label] = -np.nanprod(np.abs(deficits[label]) ** exponents, axis=1)
        elif isinstance(score_good, str) and score_good.casefold() in {"worst-case", "max"}:
            score[label] = np.nanmax(deficits[label] * weights, axis=1)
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
    result = np.asarray(value, dtype=np.float64).reshape(-1)
    if result.size != expected_size or not np.all(np.isfinite(result)):
        raise ValueError("custom score must return one finite value per sample")
    return result


def _invoke_score(
    function: ScoreFunction,
    deficits: FloatArray,
    weights: FloatArray,
    options: ScoreOptions,
) -> object:
    """Invoke a custom score with typed positional or keyword payloads."""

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
    """Convert performance/feasibility labels to acceptable/useful labels."""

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
