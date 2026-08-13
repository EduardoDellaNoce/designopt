"""Typed top-down active-learning orchestration and candidate strategies.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from designopt.geometry import Box
from designopt.surrogates.active_learning import gaussian_misclassification_acquisition
from designopt.surrogates.models import Prediction, SurrogateModel

type FloatArray = NDArray[np.float64]
type MeasureFunction = Callable[[FloatArray], FloatArray]
type ModelFactory = Callable[[], SurrogateModel]
type AcquisitionFunction = Callable[[FloatArray], FloatArray]


class CandidateMode(StrEnum):
    """Reason for requesting a new active-learning design."""

    LIMIT = "limit"
    EXPLORATION = "exploration"


class CandidateSampler(Protocol):
    """Generate sample-major candidate designs inside a box."""

    def __call__(
        self,
        design_space: Box,
        number_candidates: int,
        rng: np.random.Generator,
    ) -> FloatArray: ...


class CandidateOptimizer(Protocol):
    """Refine starts to maximize an acquisition function inside a box."""

    def __call__(
        self,
        acquisition: AcquisitionFunction,
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray: ...


@dataclass(frozen=True, slots=True)
class CandidateRequest:
    """Complete context passed to an injectable candidate strategy."""

    model: SurrogateModel
    design_space: Box
    lower_limits: FloatArray
    upper_limits: FloatArray
    iteration: int
    mode: CandidateMode
    rng: np.random.Generator


@dataclass(frozen=True, slots=True)
class CandidateSelection:
    """Selected designs and their acquisition values."""

    designs: FloatArray
    acquisition: FloatArray
    candidates: FloatArray | None = None
    candidate_acquisition: FloatArray | None = None

    def __post_init__(self) -> None:
        designs = np.asarray(self.designs, dtype=float)
        acquisition = np.asarray(self.acquisition, dtype=float).reshape(-1)
        if designs.ndim != 2 or acquisition.shape != (designs.shape[0],):
            raise ValueError("selected designs and acquisition values have incompatible shapes")
        if np.any(~np.isfinite(designs)) or np.any(~np.isfinite(acquisition)):
            raise ValueError("selected designs and acquisition values must be finite")
        object.__setattr__(self, "designs", designs.copy())
        object.__setattr__(self, "acquisition", acquisition.copy())
        if self.candidates is not None or self.candidate_acquisition is not None:
            if self.candidates is None or self.candidate_acquisition is None:
                raise ValueError("candidate designs and scores must be saved together")
            candidates = np.asarray(self.candidates, dtype=float)
            candidate_scores = np.asarray(self.candidate_acquisition, dtype=float).reshape(-1)
            if candidates.ndim != 2 or candidate_scores.shape != (candidates.shape[0],):
                raise ValueError("candidate designs and scores have incompatible shapes")
            object.__setattr__(self, "candidates", candidates.copy())
            object.__setattr__(self, "candidate_acquisition", candidate_scores.copy())


class CandidateStrategy(Protocol):
    def __call__(self, request: CandidateRequest) -> CandidateSelection: ...


def uniform_candidate_sampler(
    design_space: Box,
    number_candidates: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw uniformly distributed candidates from an axis-aligned box."""

    if number_candidates <= 0:
        raise ValueError("number_candidates must be positive")
    return rng.uniform(
        design_space.lower,
        design_space.upper,
        size=(number_candidates, design_space.dimension),
    )


def _validate_candidates(candidates: object, design_space: Box) -> FloatArray:
    result = np.asarray(candidates, dtype=float)
    if (
        result.ndim != 2
        or result.shape[1] != design_space.dimension
        or result.shape[0] == 0
        or np.any(~np.isfinite(result))
        or not np.all(design_space.classify(result)[0])
    ):
        raise ValueError("candidate generator returned invalid or out-of-bounds designs")
    return result


def _select_candidates(
    request: CandidateRequest,
    candidates: FloatArray,
    objective: AcquisitionFunction,
    number_selected: int,
    optimizer: CandidateOptimizer | None,
    save_candidates: bool,
) -> CandidateSelection:
    scores = np.asarray(objective(candidates), dtype=float).reshape(-1)
    if scores.shape != (candidates.shape[0],) or np.any(~np.isfinite(scores)):
        raise ValueError("acquisition must return one finite value per candidate")
    selected_count = min(number_selected, candidates.shape[0])
    order = np.argsort(-scores, kind="stable")[:selected_count]
    if optimizer is not None:
        refined = _validate_candidates(
            optimizer(objective, request.design_space, candidates[order], request.rng),
            request.design_space,
        )
        refined_scores = np.asarray(objective(refined), dtype=float).reshape(-1)
        if refined_scores.shape != (refined.shape[0],) or np.any(~np.isfinite(refined_scores)):
            raise ValueError("acquisition returned invalid refined scores")
        candidates = np.vstack((candidates, refined))
        scores = np.concatenate((scores, refined_scores))
        order = np.argsort(-scores, kind="stable")[:selected_count]
    return CandidateSelection(
        candidates[order],
        scores[order],
        candidates if save_candidates else None,
        scores if save_candidates else None,
    )


@dataclass(frozen=True, slots=True)
class LimitCandidateStrategy:
    """Select designs with greatest Gaussian limit-misclassification risk."""

    sampler: CandidateSampler = uniform_candidate_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        candidates = _validate_candidates(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            return gaussian_misclassification_acquisition(
                request.model.predict(designs), request.lower_limits, request.upper_limits
            )

        return _select_candidates(
            request,
            candidates,
            acquisition,
            self.number_selected,
            self.optimizer,
            self.save_candidates,
        )


@dataclass(frozen=True, slots=True)
class ExplorationCandidateStrategy:
    """Select maximum uncertainty, with maximin distance as a point-model fallback."""

    sampler: CandidateSampler = uniform_candidate_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        candidates = _validate_candidates(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            prediction: Prediction = request.model.predict(designs)
            if prediction.standard_deviation is not None:
                return np.max(prediction.standard_deviation, axis=1)
            training = request.model.design_samples
            if training is None or training.shape[0] == 0:
                return np.ones(designs.shape[0])
            scale = np.where(request.design_space.lengths > 0, request.design_space.lengths, 1.0)
            distances = np.linalg.norm(
                (designs[:, None, :] - training[None, :, :]) / scale,
                axis=2,
            )
            return np.min(distances, axis=1)

        return _select_candidates(
            request,
            candidates,
            acquisition,
            self.number_selected,
            self.optimizer,
            self.save_candidates,
        )


@dataclass(frozen=True, slots=True)
class TopDownIteration:
    iteration: int
    mode: CandidateMode
    selected_designs: FloatArray
    selected_measures: FloatArray
    acquisition: FloatArray
    candidate_selections: tuple[CandidateSelection, ...]


@dataclass(frozen=True, slots=True)
class TopDownActiveLearningResult:
    model: SurrogateModel
    design_samples: FloatArray
    measures: FloatArray
    lower_limits: FloatArray
    upper_limits: FloatArray
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[TopDownIteration, ...]


def _measure(
    function: MeasureFunction,
    designs: FloatArray,
    columns: int | None = None,
) -> FloatArray:
    measures = np.asarray(function(designs), dtype=float)
    if measures.ndim == 1:
        measures = measures[:, None]
    if (
        measures.ndim != 2
        or measures.shape[0] != designs.shape[0]
        or (columns is not None and measures.shape[1] != columns)
        or np.any(~np.isfinite(measures))
    ):
        raise ValueError("measure_function returned an invalid sample-major measure matrix")
    return measures


def _limits(value: object, columns: int, *, lower: bool) -> FloatArray:
    default = -np.inf if lower else np.inf
    array = np.asarray(default if value is None else value, dtype=float)
    result = np.broadcast_to(array, (columns,)).copy()
    result[np.isnan(result)] = default
    return result


def train_top_down(
    model_factory: ModelFactory,
    measure_function: MeasureFunction,
    initial_designs: FloatArray,
    design_space: Box,
    *,
    lower_limits: object = None,
    upper_limits: object = None,
    iterations: int = 30,
    limit_strategy: CandidateStrategy | None = None,
    exploration_strategy: CandidateStrategy | None = None,
    individual_limit_cadence: int | None = 3,
    pure_exploration_cadence: int | None = None,
    rng: np.random.Generator | None = None,
) -> TopDownActiveLearningResult:
    """Train a surrogate by alternating limit and exploration selections."""

    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    for name, cadence in (
        ("individual_limit_cadence", individual_limit_cadence),
        ("pure_exploration_cadence", pure_exploration_cadence),
    ):
        if cadence is not None and cadence <= 0:
            raise ValueError(f"{name} must be positive or None")
    designs = _validate_candidates(initial_designs, design_space)
    measures = _measure(measure_function, designs)
    lower = _limits(lower_limits, measures.shape[1], lower=True)
    upper = _limits(upper_limits, measures.shape[1], lower=False)
    if np.any(lower > upper):
        raise ValueError("lower_limits must not exceed upper_limits")
    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    limit_selector = LimitCandidateStrategy() if limit_strategy is None else limit_strategy
    exploration_selector = (
        ExplorationCandidateStrategy() if exploration_strategy is None else exploration_strategy
    )
    records: list[TopDownIteration] = []
    model = model_factory().fit(designs, measures)

    for iteration in range(1, iterations + 1):
        pure_exploration = (
            pure_exploration_cadence is not None
            and iteration % pure_exploration_cadence == 0
        )
        has_limits = bool(np.any(np.isfinite(lower) | np.isfinite(upper)))
        selections: list[CandidateSelection] = []
        mode = (
            CandidateMode.EXPLORATION
            if pure_exploration or not has_limits
            else CandidateMode.LIMIT
        )
        if mode is CandidateMode.EXPLORATION:
            request = CandidateRequest(
                model, design_space, lower, upper, iteration, mode, generator
            )
            selections.append(exploration_selector(request))
        elif individual_limit_cadence is not None and iteration % individual_limit_cadence == 0:
            for measure_index in range(measures.shape[1]):
                if np.isfinite(lower[measure_index]):
                    request_lower = np.full_like(lower, -np.inf)
                    request_upper = np.full_like(upper, np.inf)
                    request_lower[measure_index] = lower[measure_index]
                    selections.append(
                        limit_selector(
                            CandidateRequest(
                                model,
                                design_space,
                                request_lower,
                                request_upper,
                                iteration,
                                mode,
                                generator,
                            )
                        )
                    )
                if np.isfinite(upper[measure_index]):
                    request_lower = np.full_like(lower, -np.inf)
                    request_upper = np.full_like(upper, np.inf)
                    request_upper[measure_index] = upper[measure_index]
                    selections.append(
                        limit_selector(
                            CandidateRequest(
                                model,
                                design_space,
                                request_lower,
                                request_upper,
                                iteration,
                                mode,
                                generator,
                            )
                        )
                    )
        else:
            selections.append(
                limit_selector(
                    CandidateRequest(
                        model, design_space, lower, upper, iteration, mode, generator
                    )
                )
            )
        proposed = np.vstack([selection.designs for selection in selections])
        acquisition = np.concatenate([selection.acquisition for selection in selections])
        _, unique_indices = np.unique(proposed, axis=0, return_index=True)
        unique_indices = np.sort(unique_indices)
        proposed = proposed[unique_indices]
        acquisition = acquisition[unique_indices]
        is_new = np.ones(proposed.shape[0], dtype=bool)
        for index, proposal in enumerate(proposed):
            is_new[index] = not np.any(np.all(designs == proposal, axis=1))
        proposed = proposed[is_new]
        acquisition = acquisition[is_new]
        if proposed.shape[0]:
            selected_measures = _measure(measure_function, proposed, measures.shape[1])
            designs = np.vstack((designs, proposed))
            measures = np.vstack((measures, selected_measures))
            model = model_factory().fit(designs, measures)
        else:
            selected_measures = np.empty((0, measures.shape[1]), dtype=float)
        records.append(
            TopDownIteration(
                iteration,
                mode,
                proposed.copy(),
                selected_measures.copy(),
                acquisition.copy(),
                tuple(selections),
            )
        )
    return TopDownActiveLearningResult(
        model,
        designs,
        measures,
        lower,
        upper,
        initial_rng_state,
        tuple(records),
    )
