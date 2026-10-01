"""Typed top-down active-learning orchestration and candidate strategies.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from designopt.core import BottomUpMapping
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.active_learning import (
    ActiveLearningSnapshotPolicy,
    BottomUpEvaluation,
    BoxSamplingFunction,
    SnapshotMode,
    _capture_model_snapshot,
    _chosen_measure,
    _evaluate_bottom_up,
    _evaluation_limit,
    _existing_rows,
    _resolve_snapshot_policy,
    _stable_unique_rows,
    _use_performance,
    gaussian_misclassification_acquisition,
    uniform_design_box_sampler,
)
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import _real_numeric_array
from designopt.surrogate.models import (
    CascadeForwardSurrogate,
    GaussianProcessSurrogate,
    Prediction,
    SurrogateModel,
)
from designopt.surrogate.sampling import (
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_optimal_acquisition,
    sample_limit_random,
)

type MeasureFunction = Callable[[FloatArray], FloatArray]
type ModelFactory = Callable[[], SurrogateModel]
type AcquisitionFunction = Callable[[FloatArray], FloatArray]
type LimitAcquisitionFunction = Callable[[Prediction, FloatArray, FloatArray, float], FloatArray]
type AcquisitionParameterUpdater = Callable[[object, int], object]
type ConfigurableModelFactory = Callable[..., SurrogateModel]
type ConfigurableRegionalSamplingFunction = Callable[..., FloatArray]

_MAX_PAIRWISE_DISTANCE_VALUES = 1_000_000


def _minimum_scaled_distance(
    designs: FloatArray,
    training: FloatArray,
    scale: FloatArray,
) -> FloatArray:
    """Return exact nearest-neighbor distances using bounded pairwise blocks."""

    scaled_designs = designs / scale
    scaled_training = training / scale
    minima = np.full(designs.shape[0], np.inf, dtype=np.float64)
    candidate_block_size = min(designs.shape[0], 1_024)
    for candidate_start in range(0, designs.shape[0], candidate_block_size):
        candidate_stop = min(candidate_start + candidate_block_size, designs.shape[0])
        candidate_block = scaled_designs[candidate_start:candidate_stop]
        training_block_size = max(
            1,
            _MAX_PAIRWISE_DISTANCE_VALUES // candidate_block.shape[0],
        )
        candidate_minima = np.full(candidate_block.shape[0], np.inf, dtype=np.float64)
        for training_start in range(0, training.shape[0], training_block_size):
            distances = cdist(
                candidate_block,
                scaled_training[training_start : training_start + training_block_size],
            )
            candidate_minima = np.minimum(candidate_minima, np.min(distances, axis=1))
        minima[candidate_start:candidate_stop] = candidate_minima
    return minima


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


type DirectionSampler = Callable[
    [int, int, np.random.Generator],
    FloatArray,
]


@dataclass(frozen=True, slots=True)
class CandidateRequest(ImmutableArrayRecord):
    """Complete context passed to an injectable candidate strategy."""

    model: SurrogateModel
    design_space: Box
    lower_limits: FloatArray
    upper_limits: FloatArray
    iteration: int
    mode: CandidateMode
    rng: np.random.Generator
    measure_index: int | None = None
    region_lower: float | None = None
    region_upper: float | None = None
    acquisition_parameters: object = None


@dataclass(frozen=True, slots=True)
class CandidateSelection(ImmutableArrayRecord):
    """Selected designs and their acquisition values."""

    designs: FloatArray
    acquisition: FloatArray
    candidates: FloatArray | None = None
    candidate_acquisition: FloatArray | None = None
    is_in_requested_region: np.ndarray | None = None
    used_region_fallback: bool = False

    def __post_init__(self) -> None:
        designs = np.asarray(self.designs, dtype=float)
        acquisition = np.asarray(self.acquisition, dtype=float).reshape(-1)
        if designs.ndim != 2 or acquisition.shape != (designs.shape[0],):
            raise ValueError("selected designs and acquisition values have incompatible shapes")
        if np.any(~np.isfinite(designs)) or np.any(~np.isfinite(acquisition)):
            raise ValueError("selected designs and acquisition values must be finite")
        object.__setattr__(self, "designs", designs.copy())
        object.__setattr__(self, "acquisition", acquisition.copy())
        if self.is_in_requested_region is not None:
            membership = np.asarray(self.is_in_requested_region)
            if membership.dtype != np.bool_ or membership.shape != (designs.shape[0],):
                raise ValueError("is_in_requested_region must contain one boolean per selected row")
        if self.candidates is not None or self.candidate_acquisition is not None:
            if self.candidates is None or self.candidate_acquisition is None:
                raise ValueError("candidate designs and scores must be saved together")
            candidates = np.asarray(self.candidates, dtype=float)
            candidate_scores = np.asarray(self.candidate_acquisition, dtype=float).reshape(-1)
            if candidates.ndim != 2 or candidate_scores.shape != (candidates.shape[0],):
                raise ValueError("candidate designs and scores have incompatible shapes")
            object.__setattr__(self, "candidates", candidates.copy())
            object.__setattr__(self, "candidate_acquisition", candidate_scores.copy())
        ImmutableArrayRecord.__post_init__(self)


class CandidateStrategy(Protocol):
    """Select one or more active-learning candidates for a request."""

    def __call__(self, request: CandidateRequest) -> CandidateSelection: ...


class RegionalSamplingFunction(Protocol):
    """One of the six regional sampling routes."""

    def __call__(
        self,
        model: SurrogateModel,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        acquisition_parameters: object,
        *,
        rng: np.random.Generator | None = None,
    ) -> FloatArray: ...


@dataclass(frozen=True, slots=True)
class RegionalCandidateStrategy:
    """Adapt a regional sampling workflow to ``CandidateStrategy``.

    Bind route-specific Python options with ``functools.partial`` or a closure;
    the request supplies the evolving model, region, acquisition parameters,
    and generator.
    """

    sampling_function: RegionalSamplingFunction

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        if request.measure_index is None:
            raise ValueError("regional sampling requires a measure_index")
        designs = np.asarray(
            self.sampling_function(
                request.model,
                request.design_space,
                request.measure_index,
                request.region_lower,
                request.region_upper,
                request.acquisition_parameters,
                rng=request.rng,
            ),
            dtype=float,
        )
        if (
            designs.ndim != 2
            or designs.shape[1] != request.design_space.dimension
            or np.any(~np.isfinite(designs))
            or (designs.shape[0] > 0 and not np.all(request.design_space.classify(designs)[0]))
        ):
            raise ValueError("regional sampling returned invalid designs")
        return CandidateSelection(designs, np.zeros(designs.shape[0], dtype=float))


def uniform_candidate_sampler(
    design_space: Box,
    number_candidates: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw uniformly distributed candidates from an axis-aligned box.

    Parameters
    ----------
    design_space : Box
        Lower and upper bounds for every design coordinate.
    number_candidates : int
        Positive number of rows to draw.
    rng : numpy.random.Generator
        Generator controlling the uniform samples.

    Returns
    -------
    ndarray of shape (number_candidates, n_dimensions)
        Sample-major candidates inside ``design_space``.
    """

    if number_candidates <= 0:
        raise ValueError("number_candidates must be positive")
    return rng.uniform(
        design_space.lower,
        design_space.upper,
        size=(number_candidates, design_space.dimension),
    )


def normal_direction_sampler(
    number_directions: int,
    dimension: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw isotropically distributed nonzero line-search directions.

    Parameters
    ----------
    number_directions : int
        Number of direction rows.
    dimension : int
        Components per direction.
    rng : numpy.random.Generator
        Generator controlling the standard-normal draws.

    Returns
    -------
    ndarray of shape (number_directions, dimension)
        Nonzero, not-yet-normalized direction vectors.
    """

    directions = rng.normal(size=(number_directions, dimension))
    zero = np.linalg.norm(directions, axis=1) == 0.0
    while np.any(zero):
        directions[zero] = rng.normal(size=(int(np.sum(zero)), dimension))
        zero = np.linalg.norm(directions, axis=1) == 0.0
    return np.asarray(directions, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class DirectionalLineOptimizer:
    """Refine acquisition starts along random bounded directions."""

    number_directions: int = 1
    maximum_iterations: int = 100
    vector_norm: float = 2.0
    direction_sampler: DirectionSampler = normal_direction_sampler

    def __post_init__(self) -> None:
        for name, value in (
            ("number_directions", self.number_directions),
            ("maximum_iterations", self.maximum_iterations),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.vector_norm) or self.vector_norm < 1:
            raise ValueError("vector_norm must be finite and at least one")

    def __call__(
        self,
        acquisition: AcquisitionFunction,
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        points = _validate_candidates(starts, design_space)
        output = points.copy()
        for index, start in enumerate(points):
            best = start.copy()
            best_score = float(np.asarray(acquisition(best[None, :])).reshape(-1)[0])
            directions = np.asarray(
                self.direction_sampler(
                    self.number_directions,
                    design_space.dimension,
                    rng,
                ),
                dtype=np.float64,
            )
            if directions.shape != (self.number_directions, design_space.dimension):
                raise ValueError("direction_sampler returned an invalid matrix")
            norms = np.linalg.norm(directions, ord=self.vector_norm, axis=1)
            if np.any(~np.isfinite(directions)) or np.any(norms <= 0):
                raise ValueError("direction_sampler returned invalid directions")
            directions /= norms[:, None]
            for direction in directions:
                lower_step = -np.inf
                upper_step = np.inf
                for coordinate, direction_value in enumerate(direction):
                    if direction_value == 0.0:
                        continue
                    first = (design_space.lower[coordinate] - start[coordinate]) / direction_value
                    second = (design_space.upper[coordinate] - start[coordinate]) / direction_value
                    lower_step = max(lower_step, min(first, second))
                    upper_step = min(upper_step, max(first, second))
                if not lower_step < upper_step:
                    continue

                def objective(
                    step: float,
                    current_start: FloatArray = start,
                    current_direction: FloatArray = direction,
                ) -> float:
                    """Return negative acquisition along the current bounded line.

                    Parameters
                    ----------
                    step : float
                        Signed displacement along ``current_direction``.
                    current_start : ndarray of shape (n_dimensions,)
                        Captured starting design.
                    current_direction : ndarray of shape (n_dimensions,)
                        Captured normalized search direction.

                    Returns
                    -------
                    float
                        Negative acquisition used by scalar minimization.
                    """
                    design = current_start + step * current_direction
                    return -float(np.asarray(acquisition(design[None, :])).reshape(-1)[0])

                result = minimize_scalar(
                    objective,
                    method="bounded",
                    bounds=(lower_step, upper_step),
                    options={"maxiter": self.maximum_iterations},
                )
                candidate = start + float(result.x) * direction
                score = -float(result.fun)
                if score > best_score:
                    best, best_score = candidate, score
            output[index] = best
        return output


def _validate_candidates(candidates: object, design_space: Box) -> FloatArray:
    """Validate finite candidate rows lie inside the requested design box."""
    result = _real_numeric_array(candidates, name="candidate designs")
    policy = ResourceBudgetPolicy()
    if result.ndim == 2:
        policy.require_at_most(result.shape[0], "maximum_samples", "candidate designs")
        policy.estimate_allocation(
            result.shape[0], result.shape[1] + 4, operation="candidate designs"
        )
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
    """Choose the highest-scoring finite candidate rows with stable tie ordering."""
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


def _validate_strategy_options(
    number_candidates: int,
    number_selected: int,
    exploration_factor: float,
) -> None:
    """Validate positive candidate/selection counts and a nonnegative exploration factor."""
    for name, value in (
        ("number_candidates", number_candidates),
        ("number_selected", number_selected),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if exploration_factor < 0 or np.isnan(exploration_factor):
        raise ValueError("exploration_factor must be nonnegative or positive infinity")


@dataclass(frozen=True, slots=True)
class LimitCandidateStrategy:
    """Select designs with greatest Gaussian limit-misclassification risk."""

    sampler: CandidateSampler = uniform_candidate_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False
    acquisition_function: LimitAcquisitionFunction = gaussian_misclassification_acquisition
    exploration_factor: float = 0.0

    def __post_init__(self) -> None:
        _validate_strategy_options(
            self.number_candidates,
            self.number_selected,
            self.exploration_factor,
        )
        ResourceBudgetPolicy().require_at_most(
            self.number_candidates, "maximum_samples", "limit candidate pool"
        )

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        candidates = _validate_candidates(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            """Evaluate limit-misclassification scores for candidate designs.

            Parameters
            ----------
            designs : ndarray of shape (n_samples, n_dimensions)
                Candidate designs.

            Returns
            -------
            ndarray of shape (n_samples,)
                Gaussian limit-acquisition score for each candidate.
            """
            prediction = request.model.predict(designs)
            lower = request.lower_limits
            upper = request.upper_limits
            if request.measure_index is not None:
                index = request.measure_index
                prediction = Prediction(
                    prediction.mean[:, index : index + 1],
                    None
                    if prediction.standard_deviation is None
                    else prediction.standard_deviation[:, index : index + 1],
                )
                lower = lower[index : index + 1]
                upper = upper[index : index + 1]
            return self.acquisition_function(
                prediction,
                lower,
                upper,
                self.exploration_factor,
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

    def __post_init__(self) -> None:
        _validate_strategy_options(self.number_candidates, self.number_selected, 0.0)
        ResourceBudgetPolicy().require_at_most(
            self.number_candidates, "maximum_samples", "exploration candidate pool"
        )

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        candidates = _validate_candidates(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            """Evaluate uncertainty or maximin exploration scores.

            Parameters
            ----------
            designs : ndarray of shape (n_samples, n_dimensions)
                Candidate designs.

            Returns
            -------
            ndarray of shape (n_samples,)
                Predictive deviation when available, otherwise distance to the
                nearest retained training design.
            """
            prediction: Prediction = request.model.predict(designs)
            if prediction.standard_deviation is not None:
                if request.measure_index is None:
                    scores = np.max(prediction.standard_deviation, axis=1)
                else:
                    scores = prediction.standard_deviation[:, request.measure_index].copy()
            else:
                training = request.model.design_samples
                if training is None or training.shape[0] == 0:
                    scores = np.ones(designs.shape[0])
                else:
                    scale = np.where(
                        request.design_space.lengths > 0, request.design_space.lengths, 1.0
                    )
                    scores = _minimum_scaled_distance(designs, training, scale)
            if request.measure_index is not None:
                measure = prediction.mean[:, request.measure_index]
                if request.region_lower is None:
                    assert request.region_upper is not None
                    valid = measure > request.region_upper
                elif request.region_upper is None:
                    valid = measure < request.region_lower
                else:
                    valid = (measure >= request.region_lower) & (measure <= request.region_upper)
                if np.any(valid):
                    scores[~valid] = -np.finfo(float).max
            return scores

        selection = _select_candidates(
            request,
            candidates,
            acquisition,
            self.number_selected,
            self.optimizer,
            self.save_candidates,
        )
        if request.measure_index is None:
            return selection
        pool_mean = request.model.predict(candidates).mean[:, request.measure_index]
        selected_mean = request.model.predict(selection.designs).mean[:, request.measure_index]

        def membership(mean: FloatArray) -> np.ndarray:
            """Apply strict outside or inclusive between-limit membership."""
            if request.region_lower is None:
                assert request.region_upper is not None
                return mean > request.region_upper
            if request.region_upper is None:
                return mean < request.region_lower
            return (mean >= request.region_lower) & (mean <= request.region_upper)

        return replace(
            selection,
            is_in_requested_region=membership(selected_mean),
            used_region_fallback=not bool(np.any(membership(pool_mean))),
        )


@dataclass(frozen=True, slots=True)
class TopDownIteration(ImmutableArrayRecord):
    """One limit/exploration iteration and its bottom-up evaluation trace."""

    iteration: int
    mode: CandidateMode
    selected_designs: FloatArray
    selected_measures: FloatArray
    acquisition: FloatArray
    candidate_selections: tuple[CandidateSelection, ...]
    acquisition_parameters: object = None
    model_before_update: SurrogateModel | None = None
    performance: FloatArray | None = None
    physical_feasibility: FloatArray | None = None
    mapping_metadata: object = None
    model_parameters_before_update: object | None = None
    skipped_repeated_evaluations: int = 0
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True)
class TopDownActiveLearningResult(ImmutableArrayRecord):
    """Trained model, full data, initialization data, options, and iterations."""

    model: SurrogateModel
    design_samples: FloatArray
    measures: FloatArray
    lower_limits: FloatArray
    upper_limits: FloatArray
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[TopDownIteration, ...]
    design_space: Box | None = None
    initial_designs: FloatArray | None = None
    initial_performance: FloatArray | None = None
    initial_physical_feasibility: FloatArray | None = None
    initial_mapping_metadata: object = None
    measure_choice: str | int | None = None
    model_type: str | None = None
    logging_level: int | str | None = None
    save_models: bool = False
    snapshot_policy: ActiveLearningSnapshotPolicy = field(
        default_factory=ActiveLearningSnapshotPolicy
    )
    evaluated_rows: int = 0
    stop_reason: str = "iterations_completed"
    model_fits: int = 0


def _measure(
    function: MeasureFunction,
    designs: FloatArray,
    columns: int | None = None,
) -> FloatArray:
    """Evaluate finite sample-major responses with the expected row and output counts."""
    measures = _real_numeric_array(function(designs), name="measure_function response")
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
    # An omitted upper bound is the conventional zero constraint.
    # An omitted lower bound leaves that side open.
    """Broadcast and validate lower/upper limits for the model output width."""
    omitted_default = -np.inf if lower else 0.0
    nan_default = -np.inf if lower else np.inf
    array = np.asarray(omitted_default if value is None else value, dtype=float)
    result = np.broadcast_to(array, (columns,)).copy()
    result[np.isnan(result)] = nan_default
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
    individual_limit_cadence: int | float | None = 3,
    pure_exploration_cadence: int | float | None = None,
    acquisition_parameters_initial: object = None,
    acquisition_parameters_update_function: AcquisitionParameterUpdater | None = None,
    initial_model: SurrogateModel | None = None,
    save_models: bool = False,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    rng: np.random.Generator | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
) -> TopDownActiveLearningResult:
    """Train a surrogate by alternating limit and exploration selections.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory for an unfitted surrogate.
    measure_function : callable
        Maps ``(n_samples, n_dimensions)`` designs to one or more measure columns.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Initial bounded designs, ignored when ``initial_model`` is supplied.
    design_space : Box
        Bounds for initial and actively selected designs.
    lower_limits, upper_limits : array_like, optional
        Scalar or per-measure response bounds. Omitted upper bounds default to zero.
    iterations : int, default=30
        Nonnegative number of active-learning iterations.
    limit_strategy, exploration_strategy : callable, optional
        Candidate strategies; native Gaussian-risk and uncertainty strategies
        are used when omitted.
    individual_limit_cadence, pure_exploration_cadence : int or inf, optional
        Positive iteration intervals. For limit sampling, infinity disables
        split-limit rounds but retains combined rounds; None disables all limit
        rounds. Exploration supplements limit rounds; infinity/None disable it.
    acquisition_parameters_initial : object, optional
        Initial state passed through candidate requests.
    acquisition_parameters_update_function : callable, optional
        Updates acquisition state before iterations after the first.
    initial_model : SurrogateModel, optional
        Fitted model whose retained samples replace ``initial_designs``.
    save_models : bool, default=False
        Legacy alias for full-model snapshots on every iteration. When true,
        it takes precedence over ``snapshot_policy``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Typed metrics-only, parameter, cadence-checkpoint, or full-model
        retention contract. Metrics-only is the memory-safe default.
    rng : numpy.random.Generator, optional
        Generator controlling stochastic candidate selection.

    allow_repeated_evaluations : bool, default=False
        Suppress existing designs, including duplicate initialization rows.
        Set True to evaluate noisy repeat observations deliberately.
    max_evaluations : int, optional
        Hard cap on new expensive rows including initialization; resumed rows
        are uncharged. The final batch is truncated to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.

    Returns
    -------
    TopDownActiveLearningResult
        Final model, complete training matrices, normalized limits, initial RNG
        state, and one trace record per requested iteration.
    """

    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    resolved_snapshot_policy = _resolve_snapshot_policy(save_models, snapshot_policy)
    limit = _evaluation_limit(max_evaluations)
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    evaluated_rows, fits = 0, 0
    stop_reason = "iterations_completed"
    for name, cadence in (
        ("individual_limit_cadence", individual_limit_cadence),
        ("pure_exploration_cadence", pure_exploration_cadence),
    ):
        if cadence is not None and (
            isinstance(cadence, bool)
            or np.isnan(cadence)
            or cadence <= 0
            or (np.isfinite(cadence) and int(cadence) != cadence)
        ):
            raise ValueError(f"{name} must be positive or None")
    if initial_model is None:
        designs = _validate_candidates(initial_designs, design_space)
        if not allow_repeated_evaluations:
            designs = _stable_unique_rows(designs)
        if np.isfinite(limit):
            designs = designs[: int(limit)]
        if not designs.shape[0] or fit_limit == 0:
            raise ValueError("initialization requires an evaluation and model fit")
        measures = _measure(measure_function, designs)
        model = model_factory().fit(designs, measures)
        evaluated_rows, fits = designs.shape[0], 1
    else:
        if initial_model.design_samples is None or initial_model.measures is None:
            raise ValueError("initial_model must contain fitted training data")
        designs = _validate_candidates(initial_model.design_samples, design_space)
        measures = np.asarray(initial_model.measures, dtype=float)
        if measures.ndim == 1:
            measures = measures[:, None]
        if (
            measures.ndim != 2
            or measures.shape[0] != designs.shape[0]
            or np.any(~np.isfinite(measures))
        ):
            raise ValueError("initial_model measures must be a finite aligned matrix")
        model = initial_model
    initial_design_data = designs.copy()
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
    acquisition_parameters = acquisition_parameters_initial

    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
            break
        if iteration > 1 and acquisition_parameters_update_function is not None:
            acquisition_parameters = acquisition_parameters_update_function(
                acquisition_parameters, iteration
            )
        do_exploration = (
            pure_exploration_cadence is not None and iteration % pure_exploration_cadence == 0
        )
        selections: list[CandidateSelection] = []
        mode = CandidateMode.EXPLORATION if do_exploration else CandidateMode.LIMIT
        if individual_limit_cadence is not None and iteration % individual_limit_cadence == 0:
            # Sample every finite upper limit before every finite lower limit.
            for measure_index in range(measures.shape[1]):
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
                                CandidateMode.LIMIT,
                                generator,
                                measure_index,
                                None,
                                float(upper[measure_index]),
                                acquisition_parameters,
                            )
                        )
                    )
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
                                CandidateMode.LIMIT,
                                generator,
                                measure_index,
                                float(lower[measure_index]),
                                None,
                                acquisition_parameters,
                            )
                        )
                    )
        elif individual_limit_cadence is not None:
            for measure_index in range(measures.shape[1]):
                if not np.isfinite(lower[measure_index]) and not np.isfinite(upper[measure_index]):
                    continue
                selections.append(
                    limit_selector(
                        CandidateRequest(
                            model,
                            design_space,
                            lower,
                            upper,
                            iteration,
                            CandidateMode.LIMIT,
                            generator,
                            measure_index,
                            float(lower[measure_index]),
                            float(upper[measure_index]),
                            acquisition_parameters,
                        )
                    )
                )
        if do_exploration:
            for measure_index in range(measures.shape[1]):
                regions: list[tuple[float | None, float | None]] = [
                    (float(lower[measure_index]), float(upper[measure_index]))
                ]
                if np.isfinite(upper[measure_index]):
                    regions.append((None, float(upper[measure_index])))
                if np.isfinite(lower[measure_index]):
                    regions.append((float(lower[measure_index]), None))
                for region_lower, region_upper in regions:
                    selections.append(
                        exploration_selector(
                            CandidateRequest(
                                model,
                                design_space,
                                lower,
                                upper,
                                iteration,
                                CandidateMode.EXPLORATION,
                                generator,
                                measure_index,
                                region_lower,
                                region_upper,
                                acquisition_parameters,
                            )
                        )
                    )
        model_parameters_before, model_before = _capture_model_snapshot(
            resolved_snapshot_policy,
            model,
            iteration,
            iterations,
        )
        if not selections:
            records.append(
                TopDownIteration(
                    iteration,
                    mode,
                    np.empty((0, design_space.dimension)),
                    np.empty((0, measures.shape[1])),
                    np.empty(0),
                    (),
                    acquisition_parameters,
                    model_before,
                    model_parameters_before_update=model_parameters_before,
                )
            )
            continue
        for selection in selections:
            if selection.designs.shape[1] != design_space.dimension or not np.all(
                design_space.classify(selection.designs)[0]
            ):
                raise ValueError("candidate strategy returned out-of-bounds or wrong-width designs")
        proposed = np.vstack([selection.designs for selection in selections])
        acquisition = np.concatenate([selection.acquisition for selection in selections])
        _, unique_indices = np.unique(proposed, axis=0, return_index=True)
        unique_indices = np.sort(unique_indices)
        proposed = proposed[unique_indices]
        acquisition = acquisition[unique_indices]
        existing = _existing_rows(proposed, designs)
        repeated = int(np.count_nonzero(existing))
        if not allow_repeated_evaluations:
            proposed = proposed[~existing]
            acquisition = acquisition[~existing]
        if np.isfinite(limit):
            remaining = int(limit - evaluated_rows)
            proposed, acquisition = proposed[:remaining], acquisition[:remaining]
        if proposed.shape[0]:
            selected_measures = _measure(measure_function, proposed, measures.shape[1])
            designs = np.vstack((designs, proposed))
            measures = np.vstack((measures, selected_measures))
            model = model.update(proposed, selected_measures)
            evaluated_rows += proposed.shape[0]
            fits += 1
        else:
            selected_measures = np.empty((0, measures.shape[1]), dtype=float)
        records.append(
            TopDownIteration(
                iteration,
                mode,
                proposed,
                selected_measures,
                acquisition,
                tuple(selections),
                acquisition_parameters,
                model_before,
                model_parameters_before_update=model_parameters_before,
                skipped_repeated_evaluations=0 if allow_repeated_evaluations else repeated,
                repeated_evaluations=repeated if allow_repeated_evaluations else 0,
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
        design_space,
        initial_design_data,
        save_models=resolved_snapshot_policy.mode is SnapshotMode.FULL_MODELS,
        snapshot_policy=resolved_snapshot_policy,
        evaluated_rows=evaluated_rows,
        stop_reason=stop_reason,
        model_fits=fits,
    )


def _configured_regional_strategy(
    function: ConfigurableRegionalSamplingFunction,
    common_options: Mapping[str, object],
    route_options: Mapping[str, object],
) -> RegionalCandidateStrategy:
    """Bind the requested regional sampler and its immutable options."""
    options = {**common_options, **route_options}

    def sample(
        model: SurrogateModel,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        acquisition_parameters: object,
        *,
        rng: np.random.Generator | None = None,
    ) -> FloatArray:
        """Invoke the configured regional sampling function.

        Parameters
        ----------
        model : SurrogateModel
            Current fitted model.
        design_space : Box
            Candidate bounds.
        measure_index : int
            Zero-based selected response column.
        lower_limit, upper_limit : object
            Regional response bounds.
        acquisition_parameters : object
            Current acquisition state.
        rng : numpy.random.Generator, optional
            Generator controlling stochastic sampling.

        Returns
        -------
        ndarray of shape (n_candidates, n_dimensions)
            Candidate rows returned by the configured sampler.
        """
        return np.asarray(
            function(
                model,
                design_space,
                measure_index,
                lower_limit,
                upper_limit,
                acquisition_parameters,
                rng=rng,
                **options,
            ),
            dtype=np.float64,
        )

    return RegionalCandidateStrategy(sample)


def _initial_region(value: Box | FloatArray | None, design_space: Box) -> Box:
    """Resolve the bounded initial sampling region, growing an explicit region when requested."""
    if value is None:
        return design_space
    if isinstance(value, Box):
        region = value
    else:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (2, design_space.dimension) or np.any(~np.isfinite(array)):
            raise ValueError("new_model_initial_region must have shape (2, dimension)")
        region = Box(array[0], array[1])
    if (
        region.dimension != design_space.dimension
        or np.any(region.lower < design_space.lower)
        or np.any(region.upper > design_space.upper)
    ):
        raise ValueError("new_model_initial_region must lie inside the design space")
    return region


def train_top_down_mapping(
    bottom_up_mapping: BottomUpMapping | Callable[[FloatArray], object],
    design_space_lower: FloatArray,
    design_space_upper: FloatArray,
    lower_limits: object = None,
    upper_limits: object = None,
    *,
    model_type: str = "gaussian",
    initial_model: SurrogateModel | None = None,
    model_factory: ConfigurableModelFactory | None = None,
    model_options: Mapping[str, object] | None = None,
    new_model_initial_region: Box | FloatArray | None = None,
    new_model_initial_region_growth: float = 0.1,
    iterations: int = 30,
    number_initial_evaluations: int = 10,
    measure_choice: str | int = "performance",
    individual_limit_cadence: int | float | None = 3,
    pure_exploration_cadence: int | float | None = np.inf,
    acquisition_parameters_initial: object = None,
    acquisition_parameters_update_function: Callable[..., object] | None = None,
    acquisition_parameters_update_options: Mapping[str, object] | None = None,
    sampling_common_options: Mapping[str, object] | None = None,
    sampling_limits_function: ConfigurableRegionalSamplingFunction | None = None,
    sampling_limits_options: Mapping[str, object] | None = None,
    sampling_exploration_function: ConfigurableRegionalSamplingFunction | None = None,
    sampling_exploration_options: Mapping[str, object] | None = None,
    initial_sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    initial_sampling_options: Mapping[str, object] | None = None,
    limit_strategy: CandidateStrategy | None = None,
    exploration_strategy: CandidateStrategy | None = None,
    save_models: bool = False,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    logging_level: int | str | None = "info",
    logger: logging.Logger | None = None,
    rng: np.random.Generator | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
) -> TopDownActiveLearningResult:
    """Train top-down directly from a bottom-up mapping and design bounds.

    This is the high-level top-down active-learning workflow. The lower-level
    :func:`train_top_down` remains available for callers that already have a
    scalar measure callback, initial designs, and candidate strategies.

    Option bundles are mappings.  Common sampling
    options are merged with route-specific options, with route-specific values
    taking precedence.  Backend-specific model and sampler keyword arguments
    therefore remain available without weakening type and shape validation.

    Parameters
    ----------
    bottom_up_mapping : callable
        Maps sample-major designs to performance and physical-feasibility data.
    design_space_lower, design_space_upper : ndarray of shape (n_dimensions,)
        Finite design bounds.
    lower_limits, upper_limits : array_like, optional
        Limits for the selected measure columns.
    model_type : {"gaussian", "point-prediction"}
        Native default model and regional sampling family.
    initial_model : SurrogateModel, optional
        Existing fitted model; suppresses initial bottom-up sampling.
    model_factory : ConfigurableModelFactory, optional
        Configured surrogate factory overriding the family selected by
        ``model_type``.
    model_options : mapping, optional
        Keyword arguments forwarded to the selected model factory.
    new_model_initial_region : Box or ndarray, optional
        Initial-sampling box or ``(2, n_dimensions)`` lower/upper matrix.
    new_model_initial_region_growth : float
        Nonnegative fractional growth of the initial region within design bounds.
    iterations, number_initial_evaluations : int
        Active-learning iteration count and positive initial sample count.
    measure_choice : {"performance", "physical_feasibility"} or int
        Response group: 1 selects performance/solution measures; 2 selects
        physical-feasibility measures.
    individual_limit_cadence : int or float, optional
        Positive iteration interval for cycling individual finite limits;
        infinity retains combined-limit rounds; ``None`` disables all limit sampling.
    pure_exploration_cadence : int or float, optional
        Positive iteration interval for supplemental exploration; infinity or ``None``
        disables that route.
    acquisition_parameters_initial : object, optional
        Initial acquisition state passed to both regional routes.
    acquisition_parameters_update_function : callable, optional
        Callback producing the next acquisition state after each iteration.
    acquisition_parameters_update_options : mapping, optional
        Keyword arguments forwarded to the acquisition-state update callback.
    sampling_common_options : mapping, optional
        Base options merged into both regional sampling calls.
    sampling_limits_function : ConfigurableRegionalSamplingFunction, optional
        Limit-boundary sampler overriding the model-family default.
    sampling_limits_options : mapping, optional
        Route-specific options overriding common options for limit sampling.
    sampling_exploration_function : ConfigurableRegionalSamplingFunction, optional
        Regional exploration sampler overriding the model-family default.
    sampling_exploration_options : mapping, optional
        Route-specific options overriding common options for exploration.
    initial_sampling_function : BoxSamplingFunction, optional
        Initial design sampler used when ``initial_model`` is absent.
    initial_sampling_options : mapping, optional
        Keyword arguments forwarded to ``initial_sampling_function``.
    limit_strategy : CandidateStrategy, optional
        Fully configured limit candidate strategy overriding the regional
        sampling adapter.
    exploration_strategy : CandidateStrategy, optional
        Fully configured exploration candidate strategy overriding the regional
        sampling adapter.
    save_models : bool, default=False
        Legacy alias retaining every pre-update model. When true, it takes
        precedence over ``snapshot_policy``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Typed metrics-only, parameter, cadence-checkpoint, or full-model
        retention contract. Metrics-only is the memory-safe default.
    logging_level : int, str, or None
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger.
    rng : numpy.random.Generator, optional
        Generator controlling every stochastic stage.

    allow_repeated_evaluations : bool, default=False
        Suppress existing designs, including duplicate initialization rows.
        Set True to evaluate noisy repeat observations deliberately.
    max_evaluations : int, optional
        Hard cap on new expensive rows including initialization; resumed rows
        are uncharged. The final batch is truncated to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.

    Returns
    -------
    TopDownActiveLearningResult
        Model, full training data, enriched bottom-up traces, normalized options,
        and the initial RNG state.
    """

    if (
        isinstance(number_initial_evaluations, bool)
        or not isinstance(number_initial_evaluations, int)
        or number_initial_evaluations <= 0
    ):
        raise ValueError("number_initial_evaluations must be a positive integer")
    if not np.isfinite(new_model_initial_region_growth) or new_model_initial_region_growth < 0:
        raise ValueError("new_model_initial_region_growth must be nonnegative and finite")
    design_space = Box(design_space_lower, design_space_upper)
    limit = _evaluation_limit(max_evaluations)
    normalized_model_type = model_type.casefold().replace("_", "-")
    default_limit: ConfigurableRegionalSamplingFunction
    default_exploration: ConfigurableRegionalSamplingFunction
    if normalized_model_type == "gaussian":
        default_factory: ConfigurableModelFactory = GaussianProcessSurrogate
        default_limit = sample_limit_optimal_acquisition
        default_exploration = sample_exploration_optimal_acquisition
        default_parameters: object = 0.5
    elif normalized_model_type in {"point", "point-prediction", "pointprediction"}:
        normalized_model_type = "point-prediction"
        default_factory = CascadeForwardSurrogate
        default_limit = sample_limit_random
        default_exploration = sample_exploration_random
        default_parameters = 1_000_000
    else:
        raise ValueError("model_type must be 'gaussian' or 'point-prediction'")

    level = _logging_level(logging_level)
    output_logger = logging.getLogger(__name__) if logger is None else logger
    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    options = {} if model_options is None else dict(model_options)
    factory_source = default_factory if model_factory is None else model_factory

    def configured_factory() -> SurrogateModel:
        """Construct a surrogate using the mapping workflow configuration.

        Returns
        -------
        SurrogateModel
            New unfitted model from the selected factory and options.
        """
        return factory_source(**options)

    evaluations: list[BottomUpEvaluation] = []
    use_performance = _use_performance(measure_choice)

    def evaluate(designs: FloatArray) -> FloatArray:
        """Evaluate and record the selected bottom-up response group.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Designs passed to the bottom-up mapping.

        Returns
        -------
        ndarray of shape (n_samples, n_measures)
            Selected performance or physical-feasibility measures.
        """
        evaluation = _evaluate_bottom_up(bottom_up_mapping, designs)
        evaluations.append(evaluation)
        return _chosen_measure(evaluation, use_performance)

    if initial_model is None:
        number_initial_evaluations = int(min(number_initial_evaluations, limit))
        if number_initial_evaluations == 0:
            raise ValueError("initialization requires an evaluation")
        region = _initial_region(new_model_initial_region, design_space).grown(
            design_space, new_model_initial_region_growth
        )
        initial_options = {} if initial_sampling_options is None else dict(initial_sampling_options)
        if level is not None:
            output_logger.log(level, "Performing initial top-down sampling")
        initial_designs = np.asarray(
            initial_sampling_function(
                region,
                number_initial_evaluations,
                generator,
                **initial_options,
            ),
            dtype=np.float64,
        )
        initial_designs = _validate_candidates(initial_designs, region)
        if not allow_repeated_evaluations:
            initial_designs = _stable_unique_rows(initial_designs)
    else:
        initial_designs = np.empty((0, design_space.dimension), dtype=np.float64)

    common_options = {} if sampling_common_options is None else dict(sampling_common_options)
    if limit_strategy is None:
        limit_selector: CandidateStrategy = _configured_regional_strategy(
            default_limit if sampling_limits_function is None else sampling_limits_function,
            common_options,
            {} if sampling_limits_options is None else sampling_limits_options,
        )
    else:
        limit_selector = limit_strategy
    if exploration_strategy is None:
        exploration_selector: CandidateStrategy = _configured_regional_strategy(
            default_exploration
            if sampling_exploration_function is None
            else sampling_exploration_function,
            common_options,
            {} if sampling_exploration_options is None else sampling_exploration_options,
        )
    else:
        exploration_selector = exploration_strategy

    update_options = (
        {}
        if acquisition_parameters_update_options is None
        else dict(acquisition_parameters_update_options)
    )
    if acquisition_parameters_update_function is None:
        updater = None
    else:

        def updater(parameters: object, iteration: int) -> object:
            """Update acquisition parameters with configured extra options.

            Parameters
            ----------
            parameters : object
                Current acquisition state.
            iteration : int
                One-based active-learning iteration number.

            Returns
            -------
            object
                Updated acquisition state returned by the user callback.
            """
            assert acquisition_parameters_update_function is not None
            return acquisition_parameters_update_function(parameters, iteration, **update_options)

    result = train_top_down(
        configured_factory,
        evaluate,
        initial_designs,
        design_space,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        iterations=iterations,
        limit_strategy=limit_selector,
        exploration_strategy=exploration_selector,
        individual_limit_cadence=individual_limit_cadence,
        allow_repeated_evaluations=allow_repeated_evaluations,
        max_evaluations=max_evaluations,
        maximum_model_fits=maximum_model_fits,
        pure_exploration_cadence=pure_exploration_cadence,
        acquisition_parameters_initial=(
            default_parameters
            if acquisition_parameters_initial is None
            else acquisition_parameters_initial
        ),
        acquisition_parameters_update_function=updater,
        initial_model=initial_model,
        save_models=save_models,
        snapshot_policy=snapshot_policy,
        rng=generator,
    )

    evaluation_index = 0
    initial_evaluation: BottomUpEvaluation | None = None
    if initial_model is None:
        initial_evaluation = evaluations[0]
        evaluation_index = 1
    enriched_iterations: list[TopDownIteration] = []
    for record in result.iterations:
        if record.selected_designs.shape[0] == 0:
            enriched_iterations.append(record)
            continue
        evaluation = evaluations[evaluation_index]
        evaluation_index += 1
        enriched_iterations.append(
            replace(
                record,
                performance=evaluation.performance,
                physical_feasibility=evaluation.physical_feasibility,
                mapping_metadata=evaluation.metadata,
            )
        )
    return replace(
        result,
        initial_rng_state=initial_rng_state,
        iterations=tuple(enriched_iterations),
        initial_designs=initial_designs.copy(),
        initial_performance=(
            None if initial_evaluation is None else initial_evaluation.performance
        ),
        initial_physical_feasibility=(
            None if initial_evaluation is None else initial_evaluation.physical_feasibility
        ),
        initial_mapping_metadata=(
            None if initial_evaluation is None else initial_evaluation.metadata
        ),
        measure_choice=measure_choice,
        model_type=normalized_model_type,
        logging_level=logging_level,
    )
