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


def gaussian_misclassification_acquisition(
    prediction: Prediction,
    lower_limits: FloatArray,
    upper_limits: FloatArray,
) -> FloatArray:
    """Probability that a Gaussian prediction crosses any active limit.

    The returned value is high near uncertain requirement boundaries and is
    zero when the predictor exposes no uncertainty.
    """
    mean = prediction.mean
    if prediction.standard_deviation is None:
        return np.zeros(mean.shape[0])
    deviation = prediction.standard_deviation
    lower = np.asarray(lower_limits, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_limits, dtype=np.float64).reshape(-1)
    if lower.shape != (mean.shape[1],) or upper.shape != lower.shape:
        raise ValueError("limits must contain one value per predicted measure")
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
        candidates = generator.uniform(lower, upper, size=(candidate_count, x.shape[1]))
        acquisition = gaussian_misclassification_acquisition(
            model.predict(candidates), lower_limits, upper_limits
        )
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
