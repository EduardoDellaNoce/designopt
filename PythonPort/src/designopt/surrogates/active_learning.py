"""Dependency-light active learning for regression surrogates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from designopt.surrogates.models import Prediction, SurrogateModel

FloatArray = NDArray[np.float64]
MeasureFunction = Callable[[FloatArray], FloatArray]
ModelFactory = Callable[[], SurrogateModel]
AcquisitionFunction = Callable[[Prediction, FloatArray, FloatArray, float], FloatArray]
SamplingFunction = Callable[
    [FloatArray, FloatArray, int, np.random.Generator],
    FloatArray,
]


def uniform_box_sampler(
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    number_samples: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw uniformly distributed sample-major points from box bounds."""

    if isinstance(number_samples, bool) or number_samples <= 0:
        raise ValueError("number_samples must be a positive integer")
    return rng.uniform(lower_bounds, upper_bounds, size=(number_samples, lower_bounds.size))


def gaussian_misclassification_acquisition(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    exploration_factor: float = 0.0,
) -> FloatArray:
    """Return the largest signed Gaussian limit-crossing margin.

    In this acquisition definition, values nearest zero are on
    the predicted boundary, and an increasing exploration factor expands the
    uncertainty band. Positive infinity requests pure uncertainty.
    """
    mean = prediction.mean
    if prediction.standard_deviation is None:
        return np.zeros(mean.shape[0])
    deviation = prediction.standard_deviation
    lower = np.asarray(lower_limits, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_limits, dtype=np.float64).reshape(-1)
    if lower.shape != (mean.shape[1],) or upper.shape != lower.shape:
        raise ValueError("limits must contain one value per predicted measure")
    if np.any(lower > upper):
        raise ValueError("lower limits must not exceed upper limits")
    if exploration_factor == np.inf:
        return np.max(deviation, axis=1)
    if not np.isfinite(exploration_factor) or exploration_factor < 0:
        raise ValueError("exploration_factor must be nonnegative or positive infinity")
    expanded_lower = lower[None, :]
    expanded_upper = upper[None, :]
    uncertainty = exploration_factor * deviation
    below = mean < expanded_lower
    above = mean > expanded_upper
    inside_score = np.maximum(
        mean + uncertainty - expanded_upper,
        expanded_lower - (mean - uncertainty),
    )
    scores = np.where(
        below,
        mean + uncertainty - expanded_lower,
        np.where(above, expanded_upper - (mean - uncertainty), inside_score),
    )
    no_limit = ~np.isfinite(lower) & ~np.isfinite(upper)
    scores[:, no_limit] = exploration_factor * deviation[:, no_limit]
    return np.max(scores, axis=1)


def gaussian_misclassification_probability(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
) -> FloatArray:
    """Return the probability that any Gaussian prediction is misclassified."""

    mean = prediction.mean
    if prediction.standard_deviation is None:
        return np.zeros(mean.shape[0])
    deviation = prediction.standard_deviation
    lower = np.asarray(lower_limits, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_limits, dtype=np.float64).reshape(-1)
    if lower.shape != (mean.shape[1],) or upper.shape != lower.shape:
        raise ValueError("limits must contain one value per predicted measure")
    if np.any(lower > upper):
        raise ValueError("lower limits must not exceed upper limits")
    safe_deviation = np.maximum(deviation, np.finfo(float).tiny)
    probability_inside = np.ones_like(mean)
    finite_lower = np.isfinite(lower)
    finite_upper = np.isfinite(upper)
    probability_inside[:, finite_lower] *= ndtr(
        (mean[:, finite_lower] - lower[finite_lower]) / safe_deviation[:, finite_lower]
    )
    probability_inside[:, finite_upper] *= ndtr(
        (upper[finite_upper] - mean[:, finite_upper]) / safe_deviation[:, finite_upper]
    )
    predicted_inside = np.all((mean >= lower) & (mean <= upper), axis=1)
    all_inside_probability = np.prod(probability_inside, axis=1)
    return np.where(predicted_inside, 1 - all_inside_probability, all_inside_probability)


@dataclass(frozen=True, slots=True)
class ActiveLearningIteration:
    """One selected design and the candidate-pool acquisition values."""

    iteration: int
    selected_design: FloatArray
    selected_measure: FloatArray
    acquisition: float
    candidate_acquisition: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class ActiveLearningResult:
    """Final model, accumulated training data, and complete selection trace."""

    model: SurrogateModel
    design_samples: FloatArray
    measures: FloatArray
    iterations: tuple[ActiveLearningIteration, ...]


def train_active(
    model_factory: ModelFactory,
    measure_function: MeasureFunction,
    initial_designs: FloatArray,
    *,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
    iterations: int,
    candidate_count: int = 1_000,
    rng: np.random.Generator | None = None,
    save_candidate_acquisition: bool = False,
    sampling_function: SamplingFunction = uniform_box_sampler,
    acquisition_function: AcquisitionFunction = gaussian_misclassification_acquisition,
    exploration_factor: float = 0.0,
) -> ActiveLearningResult:
    """Train by repeatedly sampling the most uncertain requirement boundary."""
    if iterations < 0 or candidate_count < 1:
        raise ValueError("iterations must be nonnegative and candidate_count positive")
    x = np.asarray(initial_designs, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("initial_designs must be a nonempty sample matrix")
    lower = np.asarray(lower_bounds, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_bounds, dtype=np.float64).reshape(-1)
    if lower.shape != (x.shape[1],) or upper.shape != lower.shape or np.any(lower > upper):
        raise ValueError("bounds must match the design dimension and be ordered")
    y = np.asarray(measure_function(x), dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[0] != x.shape[0]:
        raise ValueError("measure_function returned an invalid number of rows")
    generator = rng if rng is not None else np.random.default_rng()
    records: list[ActiveLearningIteration] = []
    model = model_factory().fit(x, y)
    for iteration in range(1, iterations + 1):
        candidates = np.asarray(
            sampling_function(lower, upper, candidate_count, generator), dtype=np.float64
        )
        if (
            candidates.ndim != 2
            or candidates.shape[1] != x.shape[1]
            or candidates.shape[0] == 0
            or np.any(~np.isfinite(candidates))
            or np.any(candidates < lower)
            or np.any(candidates > upper)
        ):
            raise ValueError("sampling_function returned invalid or out-of-bounds candidates")
        acquisition = np.asarray(
            acquisition_function(
                model.predict(candidates), lower_limits, upper_limits, exploration_factor
            ),
            dtype=np.float64,
        ).reshape(-1)
        if acquisition.shape != (candidates.shape[0],) or np.any(~np.isfinite(acquisition)):
            raise ValueError("acquisition_function returned invalid scores")
        selected_index = int(np.argmax(acquisition))
        selected = candidates[selected_index : selected_index + 1]
        measured = np.asarray(measure_function(selected), dtype=np.float64)
        if measured.ndim == 1:
            measured = measured[:, None]
        if measured.shape != (1, y.shape[1]):
            raise ValueError("measure_function returned an invalid selected measure")
        records.append(
            ActiveLearningIteration(
                iteration=iteration,
                selected_design=selected[0].copy(),
                selected_measure=measured[0].copy(),
                acquisition=float(acquisition[selected_index]),
                candidate_acquisition=acquisition.copy() if save_candidate_acquisition else None,
            )
        )
        x = np.vstack((x, selected))
        y = np.vstack((y, measured))
        model = model_factory().fit(x, y)
    return ActiveLearningResult(model, x, y, tuple(records))
