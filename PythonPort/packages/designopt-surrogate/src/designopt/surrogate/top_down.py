"""Train surrogates by selecting designs near response limits and in exploration regions.

Candidate strategies receive the current model, domain, limits, and acquisition state.
Configured iteration intervals select combined limits, individual limits, and supplemental
exploration.
Accepted designs receive bottom-up evaluations before model updates.

An acquisition assigns each proposed design a score for the next evaluation.
A candidate strategy is a caller-supplied function or object that selects designs from
the current request.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal, Protocol, cast

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from designopt.core import BottomUpMapping
from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    accepted_optimizer_designs,
)
from designopt.surrogate.active_learning import (
    gaussian_misclassification_acquisition,
    uniform_design_box_sampler,
)
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    _chosen_measure,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluation_limit,
    _existing_rows,
    _initial_novel_sample,
    _model_training_data,
    _stable_unique_rows,
    _use_performance,
    _validated_evaluation_ledger,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    SnapshotMode,
    _capture_model_snapshot,
    _resolve_snapshot_policy,
)
from designopt.surrogate.learning_work import (
    CountedPredictionModel,
    LearningBudgetExceededError,
    LearningLedger,
    LearningRunOptions,
    LearningWorkEvidence,
    LearningWorkPolicy,
    effective_work_policy,
)
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import (
    RetainedPredictionModel,
    _acquisition_prediction,
    _real_numeric_array,
    select_prediction,
    validate_prediction_batch,
)
from designopt.surrogate.models import (
    CascadeForwardSurrogate,
    GaussianProcessSurrogate,
    Prediction,
    SurrogateModel,
)
from designopt.surrogate.sampling import (
    _candidate_count,
    sample_exploration_line_search,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_line_search,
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
_CONTEXTUAL_REGIONAL_SAMPLERS = (
    sample_limit_random,
    sample_exploration_random,
    sample_limit_line_search,
    sample_exploration_line_search,
    sample_limit_optimal_acquisition,
    sample_exploration_optimal_acquisition,
)


def _minimum_scaled_distance(
    designs: FloatArray,
    training: FloatArray,
    scale: FloatArray,
) -> FloatArray:
    """Return exact nearest-neighbor distances using bounded pairwise blocks.

    Nearest-neighbor distance is the distance to the closest retained design. Pairwise
    blocks limit the temporary comparison matrix.
    """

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
    """Generate sample-major (one row per sample) candidate designs inside a box."""

    def __call__(
        self,
        design_space: Box,
        number_candidates: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Draw candidate rows within the requested coordinate bounds.

        Parameters
        ----------
        design_space : Box
            Candidate domain.
        number_candidates : int
            Requested positive pool size.
        rng : numpy.random.Generator
            Random source controlling sampling.

        Returns
        -------
        ndarray of shape (n_candidates, n_dimensions)
            Finite bounded rows. Sample-major orientation puts one design in each row.
        """
        ...


class CandidateOptimizer(Protocol):
    """Refine starts to maximize an acquisition function inside a box."""

    def __call__(
        self,
        acquisition: AcquisitionFunction,
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> AcquisitionOptimizationResult | FloatArray:
        """Refine acquisition starts without leaving their bounded domain.

        Parameters
        ----------
        acquisition : callable
            Sample-major gain callback to maximize.
        design_space : Box
            Finite coordinate bounds.
        starts : ndarray of shape (n_starts, n_dimensions)
            Starting rows for independent searches.
        rng : numpy.random.Generator
            Random source controlling search decisions.

        Returns
        -------
        AcquisitionOptimizationResult or ndarray
            Refined coordinates with optional convergence evidence. An acquisition gain
            ranks candidate designs for their next expensive evaluation.
        """
        ...


type DirectionSampler = Callable[
    [int, int, np.random.Generator],
    FloatArray,
]


@dataclass(frozen=True, slots=True, eq=False)
class CandidateRequest(ImmutableArrayRecord):
    """Complete context passed to an injectable candidate strategy.

    In exploration mode, ``region_lower`` and ``region_upper`` select a response region for
    ``measure_index``.
    If both are supplied, request the interval. If only upper is supplied, request its upper
    exterior.
    If only lower is supplied, request its lower exterior.
    Random, line-search, and ``ExplorationCandidateStrategy`` include interval boundaries and
    exclude one-sided boundaries.
    Optimized acquisition includes boundaries through its nonpositive constraint-residual
    convention.

    If no eligible prediction belongs, random and line-search exploration choose the nearest
    predicted region.
    Optimized acquisition retains the lowest-objective candidate when all eligible candidates
    violate the region.
    With eligible candidates but no regional member, ``ExplorationCandidateStrategy`` uses
    ordinary scores.
    It ranks uncertainty or nearest-training distance and records ``used_region_fallback=True``.
    If no eligible candidate remains, it returns an empty selection without activating fallback.
    The selected strategy determines these policies.

    Exploration samples both acceptable intervals and rejected exterior regions.
    Learning both sides helps the surrogate distinguish acceptable and rejected designs.
    Region membership uses predictions, which new observations can contradict.

    An acquisition assigns designs scores for their next evaluation. The strategy is a
    function or object supplied by the caller.
    The evaluation ledger contains known coordinates, including observations omitted
    from the fitted model. Trainers supply their repetition policy explicitly.
    Standalone strategy requests permit repeats unless the caller disables them.
    """

    model: RetainedPredictionModel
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
    evaluation_ledger: FloatArray | None = None
    allow_repeated_evaluations: bool = True

    def __post_init__(self) -> None:
        """Validate repetition context and keep known coordinates immutable.

        Exact finite rows identify already evaluated designs. The ledger contains
        coordinates without responses; it cannot replace the model's fitting data.
        """
        if not isinstance(self.allow_repeated_evaluations, bool):
            raise ValueError("allow_repeated_evaluations must be bool")
        if self.evaluation_ledger is not None:
            object.__setattr__(
                self,
                "evaluation_ledger",
                _validated_evaluation_ledger(self.evaluation_ledger, self.design_space),
            )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class CandidateSelection(ImmutableArrayRecord):
    """Selected designs and their acquisition values.

    Acquisition values are scores used to rank designs for the next expensive
    evaluation.
    """

    designs: FloatArray
    acquisition: FloatArray
    candidates: FloatArray | None = None
    candidate_acquisition: FloatArray | None = None
    is_in_requested_region: np.ndarray | None = None
    used_region_fallback: bool = False
    optimizer_result: AcquisitionOptimizationResult | None = None

    def __post_init__(self) -> None:
        designs = _real_numeric_array(self.designs, "designs")
        acquisition = _real_numeric_array(self.acquisition, "acquisition").reshape(-1)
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
            candidates = _real_numeric_array(self.candidates, "candidates")
            candidate_scores = _real_numeric_array(
                self.candidate_acquisition, "candidate_acquisition"
            ).reshape(-1)
            if candidates.ndim != 2 or candidate_scores.shape != (candidates.shape[0],):
                raise ValueError("candidate designs and scores have incompatible shapes")
            object.__setattr__(self, "candidates", candidates.copy())
            object.__setattr__(self, "candidate_acquisition", candidate_scores.copy())
        ImmutableArrayRecord.__post_init__(self)


class CandidateStrategy(Protocol):
    """Select one or more active-learning candidates for a request."""

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Select designs using the current model and workflow context.

        Parameters
        ----------
        request : CandidateRequest
            Model, domain, response limits, random source, and known-row context.

        Returns
        -------
        CandidateSelection
            Selected designs and finite gains. The trainer validates and evaluates them.
            Known coordinates identify previous evaluations without supplying responses.
        """
        ...


class RegionalSamplingFunction(Protocol):
    """Select designs through a regional random, line-search, or acquisition route.

    Limit sampling targets requirement boundaries. Exploration sampling targets a response
    region. Each route uses the Python sampling contract declared by this protocol.
    With both limits, exploration targets the interval. Upper-only requests target the upper
    exterior.
    Lower-only requests target the lower exterior. This learns acceptable and rejected response
    regions.
    Random and line-search exploration include interval boundaries and exclude one-sided boundaries.
    Optimized acquisition includes all boundaries through nonpositive constraint residuals.
    For exploration, if no eligible candidate belongs, random and line-search routes choose the
    nearest predicted region.
    Optimized acquisition instead retains the lowest-objective eligible candidate when all violate
    the region.
    """

    def __call__(
        self,
        model: RetainedPredictionModel,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        acquisition_parameters: object,
        *,
        rng: np.random.Generator | None = None,
    ) -> FloatArray:
        """Select designs in the requested predicted-response region.

        Parameters
        ----------
        model : RetainedPredictionModel
            Current predictor and retained observations.
        design_space : Box
            Proposal coordinate bounds.
        measure_index : int
            Zero-based selected response column.
        lower_limit, upper_limit : object
            Response limits for the selected output. Limit sampling targets their boundaries.
            For exploration, both supplied limits target the interval.
            Only upper targets the upper exterior; only lower targets the lower exterior.
            Random and line-search routes include interval boundaries and exclude one-sided
            boundaries.
            Optimized acquisition includes boundaries through nonpositive constraint residuals.
        acquisition_parameters : object
            Current acquisition settings.
        rng : numpy.random.Generator or None
            Random source controlling sampling.

        Returns
        -------
        ndarray of shape (n_candidates, n_dimensions)
            Bounded candidate rows. For exploration, if no eligible candidate belongs to the region,
            random and line-search routes choose the nearest predicted region.
            Optimized acquisition retains the lowest-objective candidate when all violate the
            region.
            Membership uses model predictions rather than confirmed responses at those new designs.

        Notes
        -----
        Exploration samples exterior regions as well as acceptable intervals.
        These observations help the surrogate distinguish acceptable and rejected designs.
        """
        ...


@dataclass(frozen=True, slots=True)
class RegionalCandidateStrategy:
    """Adapt a regional sampling workflow to ``CandidateStrategy``.

    Bind route-specific Python options with ``functools.partial`` or a closure;
    the request supplies the evolving model, region, acquisition parameters,
    and generator.

    An adapter translates a regional sampler into the common candidate interface.
    functools.partial stores fixed arguments for later calls. A closure is a function
    that retains surrounding local values.
    """

    sampling_function: RegionalSamplingFunction
    with_evaluation_context: bool = False

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Select a regional pool and wrap its rows as candidate evidence.

        Parameters
        ----------
        request : CandidateRequest
            Current predictor, bounds, selected output, and regional acquisition settings.

        Returns
        -------
        CandidateSelection
            Regional rows with neutral gains. Maintained samplers also receive known-row
            context before ranking. Custom callbacks keep their existing arguments.

        Raises
        ------
        ValueError
            If the selected output is unavailable or the sampler returns invalid rows.
        """
        if request.measure_index is None:
            raise ValueError("regional sampling requires a measure_index")
        context: dict[str, object] = {}
        if self.with_evaluation_context or any(
            self.sampling_function is function for function in _CONTEXTUAL_REGIONAL_SAMPLERS
        ):
            context = {
                "evaluation_ledger": request.evaluation_ledger,
                "allow_repeated_evaluations": request.allow_repeated_evaluations,
            }
        designs = _real_numeric_array(
            cast(ConfigurableRegionalSamplingFunction, self.sampling_function)(
                request.model,
                request.design_space,
                request.measure_index,
                request.region_lower,
                request.region_upper,
                request.acquisition_parameters,
                rng=request.rng,
                **context,
            ),
            "sampling_function",
        )
        if (
            designs.ndim != 2
            or designs.shape[1] != request.design_space.dimension
            or np.any(~np.isfinite(designs))
            or (designs.shape[0] > 0 and not np.all(request.design_space.classify(designs)[0]))
        ):
            raise ValueError("regional sampling returned invalid designs")
        return CandidateSelection(designs, np.zeros(designs.shape[0], dtype=np.float64))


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
        Sample-major (one row per sample) candidates inside ``design_space``.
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

    Notes
    -----
    Isotropic means no direction is preferred. Independent standard-normal components
    give rotationally symmetric direction sampling.
    """

    directions = rng.normal(size=(number_directions, dimension))
    zero = np.linalg.norm(directions, axis=1) == 0.0
    while np.any(zero):
        directions[zero] = rng.normal(size=(int(np.sum(zero)), dimension))
        zero = np.linalg.norm(directions, axis=1) == 0.0
    return _real_numeric_array(directions, "directions")


@dataclass(frozen=True, slots=True)
class DirectionalLineOptimizer:
    """Refine acquisition starts along random bounded directions.

    An acquisition assigns each design a score for its next evaluation.
    Each normalized direction defines a bounded line search through the starting design.
    """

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
    ) -> AcquisitionOptimizationResult:
        """Maximize acquisition along finite scaled rays through each start.

        Parameters
        ----------
        acquisition : callable
            Sample-major callback returning one finite gain per design.
        design_space : Box
            Coordinate bounds used to intersect each ray with the domain.
        starts : ndarray of shape (n_starts, n_dimensions)
            Bounded starting designs.
        rng : numpy.random.Generator
            Random source passed to the direction sampler.

        Returns
        -------
        AcquisitionOptimizationResult
            Refined starts, convergence evidence, and actual optimization work.

        Raises
        ------
        ValueError
            If starts, direction rows, or acquisition gains are invalid.

        Notes
        -----
        Copy collaborator directions and scale by their largest magnitude before taking
        a norm. This keeps huge and tiny finite rays equivalent and preserves callback
        buffers. Intersect the normalized ray with the box and minimize negative gain.
        """
        points = _validate_candidates(starts, design_space)
        output = points.copy()
        converged = True
        predictor_rows = 0
        optimizer_iterations = 0
        status_codes: list[int] = []
        for index, start in enumerate(points):
            best = start.copy()
            predictor_rows += 1
            start_value = _real_numeric_array(acquisition(best[None, :]), "acquisition").reshape(-1)
            if start_value.shape != (1,) or not np.isfinite(start_value[0]):
                raise ValueError("acquisition must return one finite value per design")
            best_score = float(start_value[0])
            directions = _real_numeric_array(
                self.direction_sampler(
                    self.number_directions,
                    design_space.dimension,
                    rng,
                ),
                "direction_sampler",
            ).copy()
            if directions.shape != (self.number_directions, design_space.dimension):
                raise ValueError("direction_sampler returned an invalid matrix")
            magnitude = np.max(np.abs(directions), axis=1)
            if np.any(~np.isfinite(directions)) or np.any(magnitude <= 0):
                raise ValueError("direction_sampler returned invalid directions")
            # Scale first so a finite ray cannot overflow or underflow in its norm.
            directions /= magnitude[:, None]
            norms = np.linalg.norm(directions, ord=self.vector_norm, axis=1)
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
                    nonlocal predictor_rows
                    predictor_rows += 1
                    design = current_start + step * current_direction
                    value = _real_numeric_array(
                        acquisition(design[None, :]), "acquisition"
                    ).reshape(-1)
                    if value.shape != (1,) or not np.isfinite(value[0]):
                        raise ValueError("acquisition must return one finite value per design")
                    return -float(value[0])

                result = minimize_scalar(
                    objective,
                    method="bounded",
                    bounds=(lower_step, upper_step),
                    options={"maxiter": self.maximum_iterations},
                )
                converged = converged and bool(result.success)
                optimizer_iterations += int(result.nit)
                status_codes.append(int(result.status))
                candidate = start + float(result.x) * direction
                score = -float(result.fun)
                if score > best_score:
                    best, best_score = candidate, score
            output[index] = best
        return AcquisitionOptimizationResult(
            output,
            converged=converged,
            termination_reason="converged" if converged else "nonconvergence",
            predictor_rows=predictor_rows,
            optimizer_iterations=optimizer_iterations,
            status_codes=tuple(status_codes),
        )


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
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    region_membership: Callable[[FloatArray], BoolArray] | None = None,
) -> CandidateSelection:
    """Rank eligible finite rows before truncation, preserving stable tie ordering.

    Remove known coordinates before selecting optimizer starts and final candidates
    when the request disables repetition. Keep full pool scores for saved evidence.
    This prevents a known winner from hiding a lower-scoring novel candidate.
    If region membership is supplied, prefer eligible members of the combined
    sampled/refined pool. Use regional fallback only when that pool has no member.
    """
    scores = _real_numeric_array(objective(candidates), "objective").reshape(-1)
    if scores.shape != (candidates.shape[0],) or np.any(~np.isfinite(scores)):
        raise ValueError("acquisition must return one finite value per candidate")
    eligible = np.ones(candidates.shape[0], dtype=bool)
    if not request.allow_repeated_evaluations and request.evaluation_ledger is not None:
        eligible = ~_existing_rows(candidates, request.evaluation_ledger)
    ranked = np.flatnonzero(eligible)
    if not request.allow_repeated_evaluations:
        _, unique = np.unique(candidates[ranked], axis=0, return_index=True)
        ranked = ranked[np.sort(unique)]
    order = ranked[np.argsort(-scores[ranked], kind="stable")[:number_selected]]
    optimizer_result = None
    if optimizer is not None and order.size:
        outcome = optimizer(objective, request.design_space, candidates[order], request.rng)
        optimizer_result = outcome if isinstance(outcome, AcquisitionOptimizationResult) else None
        refined = _validate_candidates(
            accepted_optimizer_designs(
                outcome, request.design_space, nonconvergence=nonconvergence
            ),
            request.design_space,
        )
        refined_scores = _real_numeric_array(objective(refined), "objective").reshape(-1)
        if refined_scores.shape != (refined.shape[0],) or np.any(~np.isfinite(refined_scores)):
            raise ValueError("acquisition returned invalid refined scores")
        candidates = np.vstack((candidates, refined))
        scores = np.concatenate((scores, refined_scores))
        eligible = np.ones(candidates.shape[0], dtype=bool)
        if not request.allow_repeated_evaluations and request.evaluation_ledger is not None:
            eligible = ~_existing_rows(candidates, request.evaluation_ledger)
        ranked = np.flatnonzero(eligible)
        if not request.allow_repeated_evaluations:
            _, unique = np.unique(candidates[ranked], axis=0, return_index=True)
            ranked = ranked[np.sort(unique)]
    membership = None
    used_region_fallback = False
    if region_membership is not None and ranked.size:
        membership = region_membership(candidates)
        used_region_fallback = not bool(np.any(membership[ranked]))
        if not used_region_fallback:
            ranked = ranked[membership[ranked]]
    order = ranked[np.argsort(-scores[ranked], kind="stable")[:number_selected]]
    return CandidateSelection(
        candidates[order],
        scores[order],
        candidates if save_candidates else None,
        scores if save_candidates else None,
        optimizer_result=optimizer_result,
        is_in_requested_region=None if membership is None else membership[order],
        used_region_fallback=used_region_fallback,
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
    """Select designs with the largest configured limit-acquisition score.

    The default score subtracts nearest-boundary distance from exploration-scaled predictive
    deviation.
    Take the largest score across the requested outputs. At the default exploration factor zero,
    bounded outputs favor means nearest a response boundary, on either side.
    A positive factor adds uncertainty; positive infinity selects maximum predictive deviation.
    Outputs without finite limits contribute exploration-scaled deviation. At factor zero,
    their zero scores can dominate negative bounded-output scores and produce tied design rankings.

    Increasing the factor expands a band around the predicted mean.
    For a bounded output, a positive margin means this band reaches across the nearest response
    boundary.
    The Gaussian assumption models uncertain responses with normal distributions.
    This default score is a margin, not a misclassification probability.
    A custom acquisition_function defines its own ranking.
    """

    sampler: CandidateSampler = uniform_candidate_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate"
    acquisition_function: LimitAcquisitionFunction = gaussian_misclassification_acquisition
    exploration_factor: float = 0.0

    def __post_init__(self) -> None:
        _validate_strategy_options(
            self.number_candidates,
            self.number_selected,
            self.exploration_factor,
        )
        if self.nonconvergence not in {"use_candidate", "error"}:
            raise ValueError("nonconvergence must be use_candidate or error")
        ResourceBudgetPolicy().require_at_most(
            self.number_candidates, "maximum_samples", "limit candidate pool"
        )

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Rank eligible candidates by the configured limit-acquisition score.

        Parameters
        ----------
        request : CandidateRequest
            Current model, bounds, response limits, and optional known coordinates.

        Returns
        -------
        CandidateSelection
            Largest eligible gains, including eligible optimizer refinements. Remove
            known rows before truncation when repeats are disabled.

        Notes
        -----
        The default acquisition subtracts nearest-boundary distance from exploration-scaled
        deviation.
        On bounded outputs, factor zero favors means nearest a response boundary, on either side.
        A positive factor expands a band around the mean; this is a margin, not a probability.
        Take the largest output score for each design. At zero, unbounded outputs can dominate
        negative margins.
        Unbounded outputs contribute exploration-scaled deviation. Positive infinity selects only
        maximum deviation.
        """
        candidates = _validate_candidates(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
        )

        def acquisition(designs: FloatArray) -> FloatArray:
            """Evaluate the configured limit-acquisition scores for candidate designs.

            Parameters
            ----------
            designs : ndarray of shape (n_samples, n_dimensions)
                Candidate designs.

            Returns
            -------
            ndarray of shape (n_samples,)
                Gaussian limit-acquisition score for each candidate.
            """
            prediction = validate_prediction_batch(
                _acquisition_prediction(request.model, designs),
                designs.shape[0],
                request.lower_limits.size,
            )
            lower = request.lower_limits
            upper = request.upper_limits
            if request.measure_index is not None:
                index = request.measure_index
                prediction = select_prediction(prediction, index)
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
            self.nonconvergence,
        )


@dataclass(frozen=True, slots=True)
class ExplorationCandidateStrategy:
    """Select maximum uncertainty, with maximin distance as a point-model fallback.

    If both request bounds are supplied, prefer predictions in the interval, including its
    boundaries.
    If only ``region_upper`` is supplied, prefer predictions strictly above it.
    If only ``region_lower`` is supplied, prefer predictions strictly below it.
    If ``measure_index`` is None, apply no regional restriction.
    Prefer eligible regional members across the combined sampled and refined pool.
    If eligible candidates exist but none belong, rank them by ordinary uncertainty or
    maximin scores.
    Record ``used_region_fallback=True`` and false regional-membership labels for these
    returned designs.
    If no eligible candidate remains, return an empty selection without activating fallback.

    Exterior exploration learns rejected responses as well as acceptable interval responses.
    These observations help the surrogate distinguish the two regions.
    Membership uses predictions; new evaluations can disagree with them.

    Maximin chooses the candidate farthest from its nearest training design.
    A point-prediction model returns means without predictive uncertainty.
    """

    sampler: CandidateSampler = uniform_candidate_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate"

    def __post_init__(self) -> None:
        _validate_strategy_options(self.number_candidates, self.number_selected, 0.0)
        if self.nonconvergence not in {"use_candidate", "error"}:
            raise ValueError("nonconvergence must be use_candidate or error")
        ResourceBudgetPolicy().require_at_most(
            self.number_candidates, "maximum_samples", "exploration candidate pool"
        )

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Rank novel candidates by uncertainty or nearest-training distance.

        Parameters
        ----------
        request : CandidateRequest
            Current model, domain, optional region, and known-row context.

        Returns
        -------
        CandidateSelection
            Eligible exploratory designs and region-fallback evidence. Uncertainty ranks
            probabilistic models. Maximin distance ranks point-prediction models by their
            distance from the closest retained observation.
            With eligible candidates but no regional member, return ordinary score winners
            and record ``used_region_fallback=True``. An empty eligible pool returns no designs
            without activating fallback.

        Notes
        -----
        If both request bounds are supplied, prefer the interval, including its boundaries.
        If only ``region_upper`` is supplied, prefer predictions strictly above it.
        If only ``region_lower`` is supplied, prefer predictions strictly below it.
        If ``measure_index`` is None, apply no regional restriction.
        Prefer members across the combined sampled and refined pool.
        If eligible candidates exist but none belong, rank them by uncertainty or maximin distance.
        If no eligible candidate remains, return an empty selection without activating fallback.
        Exterior exploration learns rejected responses as well as acceptable interval responses.
        These observations help the surrogate distinguish the two regions; membership uses
        predictions.
        """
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
            prediction = validate_prediction_batch(
                _acquisition_prediction(request.model, designs),
                designs.shape[0],
                request.lower_limits.size,
            )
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
                eligible = np.ones(designs.shape[0], dtype=bool)
                if not request.allow_repeated_evaluations and request.evaluation_ledger is not None:
                    eligible = ~_existing_rows(designs, request.evaluation_ledger)
                if np.any(valid & eligible):
                    scores[~valid] = -np.finfo(float).max
            return scores

        def region_membership(designs: FloatArray) -> BoolArray:
            """Classify the combined pool before selection uses regional fallback.

            Predict the selected response for every sampled and refined coordinate.
            Apply strict outside bounds or inclusive between-limit bounds.
            The selector prefers eligible regional members across the entire pool.
            This prevents separate refinement batches from activating false fallback.
            """
            assert request.measure_index is not None
            mean = validate_prediction_batch(
                request.model.predict(designs), designs.shape[0], request.lower_limits.size
            ).mean[:, request.measure_index]
            if request.region_lower is None:
                assert request.region_upper is not None
                return mean > request.region_upper
            if request.region_upper is None:
                return mean < request.region_lower
            return (mean >= request.region_lower) & (mean <= request.region_upper)

        return _select_candidates(
            request,
            candidates,
            acquisition,
            self.number_selected,
            self.optimizer,
            self.save_candidates,
            self.nonconvergence,
            region_membership if request.measure_index is not None else None,
        )


@dataclass(frozen=True, slots=True, eq=False)
class TopDownIteration(ImmutableArrayRecord):
    """One limit/exploration iteration and its bottom-up evaluation trace.

    The trace is the saved record of selected designs and observed response data for
    this round.
    """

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


@dataclass(frozen=True, slots=True, eq=False)
class TopDownActiveLearningResult(ImmutableArrayRecord):
    """Trained model, full data, initialization data, options, and iterations.

    ``final_checkpoint`` contains the last completed pre-update record when the
    snapshot policy requests final retention. It remains available without a retained
    trace. An unexpected predictor-budget stop can identify finality after that record
    was streamed. The live sink still receives exactly one event per completed round;
    read the corrected final checkpoint from this result instead of replaying events.
    Metrics-only mode and retain_final=False leave this field unavailable.
    It is also None when no learning round completes.
    """

    model: SurrogateModel | None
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
    effective_options: LearningRunOptions | None = None
    work: LearningWorkEvidence = field(default_factory=LearningWorkEvidence)
    evaluation_ledger: FloatArray | None = None
    final_checkpoint: TopDownIteration | None = None


def _measure(
    function: MeasureFunction,
    designs: FloatArray,
    columns: int | None = None,
) -> FloatArray:
    """Evaluate finite sample-major (one row per sample) responses with the expected row and output
    counts.
    """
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
    # An omitted upper bound is zero, the conventional constraint limit.
    # An omitted lower bound leaves that side unrestricted.
    """Broadcast and validate lower/upper limits for the model output width."""
    omitted_default = -np.inf if lower else 0.0
    nan_default = -np.inf if lower else np.inf
    array = _real_numeric_array(omitted_default if value is None else value, "numeric values")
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
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    work_policy: LearningWorkPolicy | None = None,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
    _record_enricher: Callable[[TopDownIteration], TopDownIteration] | None = None,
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
        Candidate strategies. Defaults use a nearest-boundary margin for limit selection
        and uncertainty or nearest-training distance for exploration.
    individual_limit_cadence, pure_exploration_cadence : int or inf, optional
        Positive iteration intervals. For limit sampling, infinity disables
        split-limit rounds but retains combined rounds; None disables all limit
        rounds. Exploration supplements limit rounds; infinity/None disable it.
    acquisition_parameters_initial : object, optional
        Initial state passed through candidate requests.
    acquisition_parameters_update_function : callable, optional
        Updates acquisition state before proposals on iterations two onward.
        Receives the current state and upcoming one-based iteration number.
        Budget checks occur first and can prevent an update. There is no final post-round call.
    initial_model : SurrogateModel, optional
        Fitted model whose retained samples replace ``initial_designs``.
        Retained observations can lie outside the current proposal bounds.
    save_models : bool, default=False
        Request full-model snapshots on every iteration. If true,
        it takes precedence over ``snapshot_policy``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models. Metrics-only is
        the memory-safe default.
    rng : numpy.random.Generator, optional
        Generator controlling stochastic candidate selection.

    allow_repeated_evaluations : bool, default=False
        Exclude already observed designs, including duplicate initial rows.
        Set True to collect repeated observations of noisy functions.
    initial_evaluation_ledger : ndarray, optional
        Previously evaluated design coordinates, independent of retained fit rows.
        Historical rows can lie outside the current proposal bounds.
        These coordinates carry no responses. Suppression applies before initialization.
        Exhausted initial designs return model=None and no_novel_designs.
    max_evaluations : int, optional
        Limit new expensive evaluations, including initialization rows. Do not count
        resumed observations. Truncate the final batch to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    resource_policy : ResourceBudgetPolicy, optional
        Known array/sample/evaluation controls. Opaque implementation workspaces are excluded.
    work_policy : LearningWorkPolicy, optional
        Operation-wide predictor, proposal, retained-training and trace limits,
        including all counterpart limit and exploration routes.
    trace_sink : callable, optional
        Receive each completed TopDownIteration; retain_trace=False in work_policy
        streams records without accumulating iteration history.
        Finality discovered during the next proposal does not replay this event.
        The result's final_checkpoint provides the final retained pre-update state.
    _record_enricher : callable, optional
        Internal mapping-facade hook that adds complete response channels before
        retention accounting and live streaming. Direct callers normally omit it.

    Returns
    -------
    TopDownActiveLearningResult
        Final model, complete training matrices, normalized limits, initial random number generator
        (RNG)
        state, effective controls, completed work and optionally retained records.

    Raises
    ------
    ValueError
        If controls, sampling/prediction batches or evaluated measures are invalid.
    OverflowError
        If declared allocation, retained-training or evidence caps are exceeded.

    Notes
    -----
    Use configured intervals to select combined response limits, individual limits, and
    supplemental exploration. Combine eligible proposals, evaluate actual responses, and
    update the current model. Share prediction and proposal budgets across limit and
    exploration routes.

    A factory creates a new model. A callable is a function or object supporting a
    function call.
    Cadence is the interval between the indicated kinds of training rounds. Acquisition
    scores rank proposed designs.
    A snapshot is an independent saved state copy; checkpoints retain such copies at
    selected rounds.
    The trace is the sequence of completed-round records; streaming passes records to a
    caller function as they complete.
    """

    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    no_progress = 0
    resource = resource_policy or ResourceBudgetPolicy()
    ledger = LearningLedger(effective_work_policy(work_policy, resource))
    resolved_snapshot_policy = _resolve_snapshot_policy(save_models, snapshot_policy)
    limit = _evaluation_limit(max_evaluations)
    if resource_policy is not None:
        limit = min(limit, resource.maximum_evaluations)
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    evaluated_rows, fits = 0, 0
    stop_reason = "iterations_completed"
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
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
    limit_selector = LimitCandidateStrategy() if limit_strategy is None else limit_strategy
    exploration_selector = (
        ExplorationCandidateStrategy() if exploration_strategy is None else exploration_strategy
    )
    for enabled, selector in (
        (individual_limit_cadence is not None, limit_selector),
        (
            pure_exploration_cadence is not None and np.isfinite(pure_exploration_cadence),
            exploration_selector,
        ),
    ):
        if enabled and isinstance(selector, (LimitCandidateStrategy, ExplorationCandidateStrategy)):
            resource.require_at_most(
                selector.number_candidates, "maximum_samples", "top-down candidate strategy"
            )
            resource.estimate_allocation(
                selector.number_candidates,
                4 * design_space.dimension + 8,
                operation="top-down candidate strategy",
            )
    if initial_model is None:
        supplied = _real_numeric_array(initial_designs, "initial_designs")
        designs = (
            supplied
            if supplied.shape == (0, design_space.dimension)
            else _validate_candidates(supplied, design_space)
        )
        designs = _eligible_evaluation_rows(designs, known, allow_repeated_evaluations)
        if np.isfinite(limit):
            designs = designs[: int(limit)]
        if fit_limit == 0 or limit == 0:
            raise ValueError("initialization requires an evaluation and model fit")
        if not designs.shape[0]:
            columns = max(np.asarray(lower_limits).size, np.asarray(upper_limits).size, 1)
            lower = _limits(lower_limits, columns, lower=True)
            upper = _limits(upper_limits, columns, lower=False)
            if np.any(lower > upper):
                raise ValueError("lower_limits must not exceed upper_limits")
            return TopDownActiveLearningResult(
                None,
                designs,
                np.empty((0, columns)),
                lower,
                upper,
                initial_rng_state,
                (),
                design_space,
                designs.copy(),
                stop_reason="no_novel_designs",
                effective_options=LearningRunOptions(
                    iterations,
                    0,
                    None if np.isinf(limit) else int(limit),
                    None if np.isinf(fit_limit) else int(fit_limit),
                    allow_repeated_evaluations,
                    resource,
                    ledger.policy,
                    initial_rng_state,
                ),
                work=ledger.evidence(),
                evaluation_ledger=known,
            )
        resource.require_at_most(designs.shape[0], "maximum_samples", "top-down initialization")
        resource.estimate_allocation(
            designs.shape[0], designs.shape[1], copies=3, operation="top-down initialization"
        )
        ledger.require_training(designs.shape[0])
        measures = _measure(measure_function, designs)
        model = model_factory().fit(designs, measures)
        evaluated_rows, fits = designs.shape[0], 1
        ledger.fit_completed(model)
    else:
        designs, measures = _model_training_data(initial_model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")
        model = initial_model
    known = _stable_unique_rows(np.vstack((known, designs)))
    ledger.require_training(designs.shape[0])
    initial_design_data = designs.copy()
    lower = _limits(lower_limits, measures.shape[1], lower=True)
    upper = _limits(upper_limits, measures.shape[1], lower=False)
    if np.any(lower > upper):
        raise ValueError("lower_limits must not exceed upper_limits")
    per_route_bytes = sum(
        strategy.number_candidates * (design_space.dimension + 1) * 8
        for strategy in (limit_selector, exploration_selector)
        if isinstance(strategy, (LimitCandidateStrategy, ExplorationCandidateStrategy))
        and strategy.save_candidates
    )
    ledger.preflight_history(
        model,
        iterations,
        measures.shape[1] * 3 * per_route_bytes,
        measures.shape[1] * 5,
        resolved_snapshot_policy,
    )
    records: list[TopDownIteration] = []
    acquisition_parameters = acquisition_parameters_initial
    pending_checkpoint: TopDownIteration | None = None
    pending_charged = False
    pending_final_needed = (
        resolved_snapshot_policy.retain_final
        and resolved_snapshot_policy.mode in {SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS}
        and ledger.policy.maximum_predictor_rows is not None
    )

    def complete_round(record: TopDownIteration, actual_final: bool) -> None:
        """Account complete channels, retain one pending checkpoint, and emit one live record.

        Parameters
        ----------
        record : TopDownIteration
            Completed pre-update evidence, including a pending snapshot when needed.
        actual_final : bool
            Whether configured work or progress already identifies this round as final.

        Notes
        -----
        Enrich response channels before charging retained bytes. Keep cadence-selected
        state in the live trace. A predictor cap can stop the next proposal unexpectedly,
        so reserve one additional pre-update record until finality becomes known.
        Replace this reservation on the next completed round; never replay sink events.
        """
        nonlocal pending_checkpoint, pending_charged
        if _record_enricher is not None:
            record = _record_enricher(record)
        emitted = record
        if not resolved_snapshot_policy.retains_iteration(
            record.iteration, iterations, actual_final=actual_final
        ) and (
            record.model_before_update is not None
            or record.model_parameters_before_update is not None
        ):
            emitted = replace(record, model_before_update=None, model_parameters_before_update=None)
        if pending_charged:
            ledger.replace_retained(pending_checkpoint, None)
        pending_checkpoint, pending_charged = None, False
        ledger.completed_rounds += 1
        if ledger.policy.retain_trace:
            ledger.retain(emitted)
            records.append(emitted)
        if resolved_snapshot_policy.retain_final and (
            record.model_before_update is not None
            or record.model_parameters_before_update is not None
        ):
            pending_checkpoint = record
            if not ledger.policy.retain_trace or record is not emitted:
                ledger.retain(record)
                pending_charged = True
        if trace_sink is not None:
            trace_sink(emitted)

    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
            break
        if not ledger.begin_round():
            stop_reason = "proposal_round_budget"
            break
        if iteration > 1 and acquisition_parameters_update_function is not None:
            acquisition_parameters = acquisition_parameters_update_function(
                acquisition_parameters, iteration
            )
        do_exploration = (
            pure_exploration_cadence is not None and iteration % pure_exploration_cadence == 0
        )
        prediction_model = CountedPredictionModel(model, ledger)
        selections: list[CandidateSelection] = []
        mode = CandidateMode.EXPLORATION if do_exploration else CandidateMode.LIMIT
        try:
            if individual_limit_cadence is not None and iteration % individual_limit_cadence == 0:
                # Sample finite upper limits before finite lower limits.
                for measure_index in range(measures.shape[1]):
                    if np.isfinite(upper[measure_index]):
                        request_lower = np.full_like(lower, -np.inf)
                        request_upper = np.full_like(upper, np.inf)
                        request_upper[measure_index] = upper[measure_index]
                        selections.append(
                            limit_selector(
                                CandidateRequest(
                                    prediction_model,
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
                                    evaluation_ledger=known,
                                    allow_repeated_evaluations=allow_repeated_evaluations,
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
                                    prediction_model,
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
                                    evaluation_ledger=known,
                                    allow_repeated_evaluations=allow_repeated_evaluations,
                                )
                            )
                        )
            elif individual_limit_cadence is not None:
                for measure_index in range(measures.shape[1]):
                    if not np.isfinite(lower[measure_index]) and not np.isfinite(
                        upper[measure_index]
                    ):
                        continue
                    selections.append(
                        limit_selector(
                            CandidateRequest(
                                prediction_model,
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
                                evaluation_ledger=known,
                                allow_repeated_evaluations=allow_repeated_evaluations,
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
                                    prediction_model,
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
                                    evaluation_ledger=known,
                                    allow_repeated_evaluations=allow_repeated_evaluations,
                                )
                            )
                        )
        except LearningBudgetExceededError:
            stop_reason = "predictor_row_budget"
            break
        if not selections:
            no_progress += 1
            actual_final = (
                no_progress >= ledger.policy.maximum_no_progress_rounds
                or iteration == iterations
                or ledger.proposal_rounds == ledger.policy.maximum_proposal_rounds
                or ledger.requested_predictor_rows == ledger.policy.maximum_predictor_rows
            )
            model_parameters_before, model_before = _capture_model_snapshot(
                resolved_snapshot_policy,
                model,
                iteration,
                iterations,
                actual_final=actual_final or pending_final_needed,
            )
            record = TopDownIteration(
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
            complete_round(record, actual_final)
            if no_progress >= ledger.policy.maximum_no_progress_rounds and iteration < iterations:
                stop_reason = "no_novel_designs"
                break
            continue
        for selection in selections:
            if selection.designs.shape[1] != design_space.dimension or not np.all(
                design_space.classify(selection.designs)[0]
            ):
                raise ValueError("candidate strategy returned out-of-bounds or wrong-width designs")
        proposed = np.vstack([selection.designs for selection in selections])
        acquisition = np.concatenate([selection.acquisition for selection in selections])
        if not allow_repeated_evaluations:
            _, unique_indices = np.unique(proposed, axis=0, return_index=True)
            unique_indices = np.sort(unique_indices)
            proposed = proposed[unique_indices]
            acquisition = acquisition[unique_indices]
        existing = _existing_rows(proposed, known)
        repeated = int(np.count_nonzero(existing))
        if not allow_repeated_evaluations:
            proposed = proposed[~existing]
            acquisition = acquisition[~existing]
        if np.isfinite(limit):
            remaining = int(limit - evaluated_rows)
            proposed, acquisition = proposed[:remaining], acquisition[:remaining]
        ledger.require_training(designs.shape[0] + proposed.shape[0])
        no_progress = no_progress + 1 if not proposed.shape[0] else 0
        actual_final = (
            evaluated_rows + proposed.shape[0] >= limit
            or fits + int(bool(proposed.shape[0])) >= fit_limit
            or no_progress >= ledger.policy.maximum_no_progress_rounds
            or iteration == iterations
            or ledger.proposal_rounds == ledger.policy.maximum_proposal_rounds
            or ledger.requested_predictor_rows == ledger.policy.maximum_predictor_rows
        )
        model_parameters_before, model_before = _capture_model_snapshot(
            resolved_snapshot_policy,
            model,
            iteration,
            iterations,
            actual_final=actual_final or pending_final_needed,
        )
        if proposed.shape[0]:
            selected_measures = _measure(measure_function, proposed, measures.shape[1])
            known = _stable_unique_rows(np.vstack((known, proposed)))
            designs = np.vstack((designs, proposed))
            measures = np.vstack((measures, selected_measures))
            model = model.update(proposed, selected_measures)
            evaluated_rows += proposed.shape[0]
            fits += 1
            ledger.fit_completed(model)
        else:
            selected_measures = np.empty((0, measures.shape[1]), dtype=float)
        record = TopDownIteration(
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
        complete_round(record, actual_final)
        if no_progress >= ledger.policy.maximum_no_progress_rounds and iteration < iterations:
            stop_reason = "no_novel_designs"
            break
    if (
        pending_checkpoint is not None
        and ledger.policy.retain_trace
        and records
        and records[-1] is not pending_checkpoint
    ):
        if pending_charged:
            ledger.replace_retained(pending_checkpoint, None)
        ledger.replace_retained(records[-1], pending_checkpoint)
        records[-1] = pending_checkpoint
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
        effective_options=LearningRunOptions(
            iterations,
            0,
            None if np.isinf(limit) else int(limit),
            None if np.isinf(fit_limit) else int(fit_limit),
            allow_repeated_evaluations,
            resource,
            ledger.policy,
            initial_rng_state,
            {
                "snapshot_policy": resolved_snapshot_policy,
                "individual_limit_cadence": individual_limit_cadence,
                "pure_exploration_cadence": pure_exploration_cadence,
                "acquisition_parameters_initial": acquisition_parameters_initial,
            },
        ),
        work=ledger.evidence(),
        evaluation_ledger=known,
        final_checkpoint=pending_checkpoint,
    )


def _configured_regional_strategy(
    function: ConfigurableRegionalSamplingFunction,
    common_options: Mapping[str, object],
    route_options: Mapping[str, object],
) -> RegionalCandidateStrategy:
    """Return a sampling function with the requested regional options.

    Combine the option names and retain their values for later sampler calls.
    Regional options replace common options with the same name. The new
    dictionary copies entries, but nested lists, arrays, and objects remain shared.
    This is a shallow copy. Nested mutable values can change because their state remains
    shared with the caller.
    """
    options = {**common_options, **route_options}
    with_context = any(function is sampler for sampler in _CONTEXTUAL_REGIONAL_SAMPLERS)

    def sample(
        model: RetainedPredictionModel,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        acquisition_parameters: object,
        *,
        rng: np.random.Generator | None = None,
        evaluation_ledger: FloatArray | None = None,
        allow_repeated_evaluations: bool = True,
    ) -> FloatArray:
        """Invoke the configured regional sampling function.

        Parameters
        ----------
        model : SurrogateModel
            Current fitted model.
        design_space : Box
            Candidate bounds.
        measure_index : int
            Zero-based (first index is 0) selected response column.
        lower_limit, upper_limit : object
            Regional response bounds.
        acquisition_parameters : object
            Current acquisition state.
        rng : numpy.random.Generator, optional
            Generator controlling stochastic sampling.
        evaluation_ledger : ndarray or None
            Known coordinates forwarded only to maintained contextual samplers.
        allow_repeated_evaluations : bool, default=True
            Workflow repetition policy. Custom callback arguments remain unchanged.

        Returns
        -------
        ndarray of shape (n_candidates, n_dimensions)
            Candidate rows returned by the configured sampler.
        """
        context = (
            {
                "evaluation_ledger": evaluation_ledger,
                "allow_repeated_evaluations": allow_repeated_evaluations,
            }
            if with_context
            else {}
        )
        return _real_numeric_array(
            function(
                model,
                design_space,
                measure_index,
                lower_limit,
                upper_limit,
                acquisition_parameters,
                rng=rng,
                **{**options, **context},
            ),
            "function",
        )

    return RegionalCandidateStrategy(sample, with_evaluation_context=with_context)


def _initial_region(value: Box | FloatArray | None, design_space: Box) -> Box:
    """Resolve an initial sampling box contained in the design space.

    Parameters
    ----------
    value : Box, ndarray of shape (2, n_dimensions), or None
        Explicit initial region, or ``None`` to use the full design space.
        Array rows contain lower and upper bounds.
    design_space : Box
        Inclusive permitted design domain.

    Returns
    -------
    Box
        Validated initial region. This function does not grow its bounds.

    Raises
    ------
    ValueError
        If ``new_model_initial_region`` has incompatible, nonfinite, or out-of-domain bounds.

    Notes
    -----
    Initial sampling must use a region inside the permitted domain.
    The caller applies any requested growth after validation, while keeping that domain.
    """
    if value is None:
        return design_space
    if isinstance(value, Box):
        region = value
    else:
        array = _real_numeric_array(value, "value")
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
    point_candidate_count: int | None = None,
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
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    work_policy: LearningWorkPolicy | None = None,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
) -> TopDownActiveLearningResult:
    """Train top-down directly from a bottom-up mapping and design bounds.

    This function provides the high-level top-down active-learning workflow. The lower-level
    :func:`train_top_down` remains available for callers that already have a
    scalar measure callback, initial designs, and candidate strategies.

    Option bundles are mappings.  Common sampling
    options are merged with route-specific options, with route-specific values
    taking precedence.  Implementation-specific model and sampler keyword arguments
    therefore remain available without weakening type and shape validation.

    Parameters
    ----------
    bottom_up_mapping : callable
        Maps sample-major (one row per sample) designs to performance and physical-feasibility data.
    design_space_lower, design_space_upper : ndarray of shape (n_dimensions,)
        Finite design bounds.
    lower_limits, upper_limits : array_like, optional
        Limits for the selected measure columns.
    point_candidate_count : int or None, default=None
        Omission requests 1000 random candidates and reduces that count to fit
        both caps with twenty percent estimated-memory headroom. Explicit counts
        must fit before physical initialization. Callback workspace is excluded.
        Default point-model candidates per route. Larger reviewed pools, including
        one million, require an explicit request. Acquisition state overrides it.
    model_type : {"gaussian", "point-prediction"}, default="gaussian"
        Select the default model, regional samplers, and omitted acquisition state.
        Gaussian uses ``GaussianProcessSurrogate`` and optimized acquisition samplers.
        Point prediction uses ``CascadeForwardSurrogate`` and random maximin samplers.
        See Notes for the named routes and their acquisition-state meanings.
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
        For Gaussian defaults, omission supplies exploration factor 0.5 to the limit sampler.
        Regional Gaussian exploration ignores this state and maximizes pure predictive uncertainty.
        For point defaults, the state specifies a positive candidate count for both random samplers.
        Omission requests ``point_candidate_count`` or an automatically capped pool of 1000.
        A mapping can supply ``ExplorationFactor`` or ``NumberOfCandidates`` for the respective
        default route.
        Custom samplers or strategies define their own acquisition-state meanings.
    acquisition_parameters_update_function : callable, optional
        Callback updating acquisition state before proposals on iterations two onward.
        Receives the current state and upcoming one-based iteration number, with configured keyword
        options.
        Budget checks occur first and can prevent an update. There is no final post-round call.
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
        Retain every pre-update model. If true, it takes
        precedence over ``snapshot_policy``.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models. Metrics-only is
        the memory-safe default.
    logging_level : int, str, or None
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger.
    rng : numpy.random.Generator, optional
        Generator controlling every stochastic stage.

    allow_repeated_evaluations : bool, default=False
        Exclude already observed designs, including duplicate initial rows.
        Set True to collect repeated observations of noisy functions.
    initial_evaluation_ledger : ndarray, optional
        Known evaluation coordinates without responses. Initial and later batches
        suppress these rows unless repeats are enabled. Three exhausted initial
        proposals return model=None with no_novel_designs and zero fits/evaluations.
    max_evaluations : int, optional
        Limit new expensive evaluations, including initialization rows. Do not count
        resumed observations. Truncate the final batch to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    resource_policy : ResourceBudgetPolicy, optional
        Known sample/allocation/evaluation controls, forwarded to maintained
        regional sampler defaults when explicitly supplied.
    work_policy : LearningWorkPolicy, optional
        Operation-wide work, progress and trace-retention controls.
    trace_sink : callable, optional
        Receives completed TopDownIteration records with all available bottom-up
        channels and metadata, including when retain_trace=False.

    Returns
    -------
    TopDownActiveLearningResult
        Model, full training data, enriched bottom-up traces, normalized options,
        and the initial random number generator (RNG) state.

    Raises
    ------
    ValueError
        If initialization, controls or collaborator outputs violate the input and result rules.
    OverflowError
        If declared sample, allocation, training or evidence caps are exceeded.

    Notes
    -----
    Select the requested bottom-up response group and configure its regional candidate
    routes. Merge common sampling options before route-specific overrides. Resume from
    retained observations when an initial model is supplied.

    With ``model_type="gaussian"``, construct ``GaussianProcessSurrogate``.
    Use ``sample_limit_optimal_acquisition`` for limit sampling and
    ``sample_exploration_optimal_acquisition`` for regional exploration.
    Both routes use local acquisition optimization from sampled trial starts.
    The default limit state is exploration factor 0.5. Its score is ``0.5*sigma - d``.
    Here sigma is predictive standard deviation; d is predicted-mean distance to the nearer finite
    response boundary.
    This factor balances uncertainty against boundary proximity; the score is a margin, not a
    probability.
    Regional exploration maximizes predictive uncertainty subject to its predicted-region constraint
    and ignores the state.

    With ``model_type="point-prediction"``, construct the nonlinear cascade-forward neural network
    ``CascadeForwardSurrogate``.
    Use ``sample_limit_random`` for limit sampling and ``sample_exploration_random`` for regional
    exploration.
    Both routes rank sampled candidates by distance from their nearest retained training design.
    Limit sampling first applies a boundary-proximity cutoff; exploration first prefers the
    requested response region.
    If no exploration candidate belongs, choose the nearest predicted region instead.
    The acquisition state is their candidate count. Omission requests 1000 candidates per route.
    Automatic reduction respects row and estimated-memory caps with twenty percent memory headroom.
    An explicit ``point_candidate_count`` replaces that request; supplied acquisition state takes
    precedence over it.

    A supplied ``model_factory`` overrides model construction; ``initial_model`` resumes an existing
    fitted model.
    Supplied regional samplers or candidate strategies override their corresponding default routes.
    ``model_type`` still selects remaining default routes and the omitted acquisition state.
    Choose overrides that support those remaining model and sampler contracts.

    A mapping stores option names as keys and their settings as values. A factory
    creates a new model.
    Cadence is the interval between the indicated kinds of training rounds. Acquisition
    scores rank proposed designs.
    A point-prediction model supplies means without uncertainty; a Gaussian process also
    models response variation.
    A snapshot is an independent saved state copy; checkpoints retain such copies at
    selected rounds.
    The trace stores completed-round records, and each response channel is a response
    group such as performance or physical feasibility.
    """

    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if (
        isinstance(number_initial_evaluations, bool)
        or not isinstance(number_initial_evaluations, int)
        or number_initial_evaluations <= 0
    ):
        raise ValueError("number_initial_evaluations must be a positive integer")
    if not np.isfinite(new_model_initial_region_growth) or new_model_initial_region_growth < 0:
        raise ValueError("new_model_initial_region_growth must be nonnegative and finite")
    design_space = Box(design_space_lower, design_space_upper)
    resource = resource_policy or ResourceBudgetPolicy()
    work = work_policy or LearningWorkPolicy()
    limit = _evaluation_limit(max_evaluations)
    if resource_policy is not None:
        limit = min(limit, resource.maximum_evaluations)
    automatic_candidate_count = (
        point_candidate_count is None and acquisition_parameters_initial is None
    )
    requested_point_count = 1_000 if point_candidate_count is None else point_candidate_count
    if (
        isinstance(requested_point_count, bool)
        or not isinstance(requested_point_count, int)
        or requested_point_count < 1
    ):
        raise ValueError("point_candidate_count must be a positive integer")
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
        default_parameters = requested_point_count
    else:
        raise ValueError("model_type must be 'gaussian' or 'point-prediction'")

    effective_candidate_count = 0
    candidate_budget: dict[str, object] | None = None
    random_limit = (
        limit_strategy is None
        and individual_limit_cadence is not None
        and (
            (default_limit if sampling_limits_function is None else sampling_limits_function)
            is sample_limit_random
        )
    )
    random_exploration = (
        exploration_strategy is None
        and pure_exploration_cadence is not None
        and np.isfinite(pure_exploration_cadence)
        and (
            (
                default_exploration
                if sampling_exploration_function is None
                else sampling_exploration_function
            )
            is sample_exploration_random
        )
    )
    common_options = {} if sampling_common_options is None else dict(sampling_common_options)
    if resource_policy is not None:
        common_options.setdefault("resource_policy", resource)
    candidate_resource = resource
    for enabled, route_options in (
        (random_limit, sampling_limits_options),
        (random_exploration, sampling_exploration_options),
    ):
        if enabled:
            supplied_policy = {**common_options, **dict(route_options or {})}.get(
                "resource_policy", resource
            )
            if not isinstance(supplied_policy, ResourceBudgetPolicy):
                raise TypeError("random sampling resource_policy must be a ResourceBudgetPolicy")
            candidate_resource = replace(
                candidate_resource,
                maximum_samples=min(
                    candidate_resource.maximum_samples, supplied_policy.maximum_samples
                ),
                maximum_memory_estimate_bytes=min(
                    candidate_resource.maximum_memory_estimate_bytes,
                    supplied_policy.maximum_memory_estimate_bytes,
                ),
            )
    if random_limit or random_exploration:
        candidate_parameters = (
            default_parameters
            if acquisition_parameters_initial is None
            else acquisition_parameters_initial
        )
        if isinstance(candidate_parameters, (int, np.integer)) or (
            isinstance(candidate_parameters, Mapping)
            and any(
                name in candidate_parameters
                for name in ("NumberOfCandidates", "number_of_candidates")
            )
        ):
            if automatic_candidate_count:
                requested_count = requested_point_count
                effective_candidate_count = min(
                    requested_count,
                    candidate_resource.maximum_samples,
                    (candidate_resource.maximum_memory_estimate_bytes * 4 // 5)
                    // (8 * (4 * design_space.dimension + 8)),
                )
                if effective_candidate_count < 1:
                    raise OverflowError("automatic random candidate pool cannot fit one row")
                default_parameters = effective_candidate_count
            else:
                effective_candidate_count = _candidate_count(
                    candidate_parameters, candidate_resource
                )
                requested_count = effective_candidate_count
            estimated_bytes = candidate_resource.estimate_allocation(
                effective_candidate_count,
                4 * design_space.dimension + 8,
                operation="top-down random candidates",
            )
            candidate_budget = {
                "requested_count": requested_count,
                "effective_count": effective_candidate_count,
                "estimated_bytes": estimated_bytes,
                "automatic": automatic_candidate_count,
            }
        else:
            _candidate_count(candidate_parameters, candidate_resource)

    level = _logging_level(logging_level)
    output_logger = logging.getLogger(__name__) if logger is None else logger
    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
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

    initial_evaluation_data: BottomUpEvaluation | None = None
    latest_evaluation: BottomUpEvaluation | None = None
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
        nonlocal initial_evaluation_data, latest_evaluation
        evaluation = _evaluate_bottom_up(bottom_up_mapping, designs)
        latest_evaluation = evaluation
        if initial_model is None and initial_evaluation_data is None:
            initial_evaluation_data = evaluation
        return _chosen_measure(evaluation, use_performance)

    def enrich_record(record: TopDownIteration) -> TopDownIteration:
        """Attach complete bottom-up channels before byte accounting or streaming.

        Parameters
        ----------
        record : TopDownIteration
            Newly completed low-level selection/evaluation evidence.

        Returns
        -------
        TopDownIteration
            Complete response evidence for the selected rows. Empty rounds keep
            unavailable channels. Only the latest evaluation is needed, so this
            enrichment does not accumulate a separate evaluation history.
        """
        if record.selected_designs.shape[0] and latest_evaluation is not None:
            record = replace(
                record,
                performance=latest_evaluation.performance,
                physical_feasibility=latest_evaluation.physical_feasibility,
                mapping_metadata=latest_evaluation.metadata,
            )
        return record

    if initial_model is None:
        number_initial_evaluations = int(min(number_initial_evaluations, limit))
        resource.require_at_most(
            number_initial_evaluations, "maximum_samples", "top-down initialization"
        )
        resource.estimate_allocation(
            number_initial_evaluations,
            design_space.dimension,
            copies=3,
            operation="top-down initialization",
        )
        LearningLedger(work).require_training(number_initial_evaluations)
        if number_initial_evaluations == 0:
            raise ValueError("initialization requires an evaluation")
        region = _initial_region(new_model_initial_region, design_space).grown(
            design_space, new_model_initial_region_growth
        )
        initial_options = {} if initial_sampling_options is None else dict(initial_sampling_options)
        if level is not None:
            output_logger.log(level, "Performing initial top-down sampling")
        initial_designs = _initial_novel_sample(
            initial_sampling_function,
            region,
            number_initial_evaluations,
            generator,
            initial_options,
            known,
            allow_repeated_evaluations,
        )
    else:
        initial_designs = np.empty((0, design_space.dimension), dtype=np.float64)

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
        initial_evaluation_ledger=known,
        max_evaluations=max_evaluations,
        maximum_model_fits=maximum_model_fits,
        resource_policy=resource_policy,
        work_policy=work,
        trace_sink=trace_sink,
        _record_enricher=enrich_record,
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

    initial_evaluation = initial_evaluation_data if initial_model is None else None
    if level is not None:
        output_logger.log(
            level, "Completed %d rounds; %s", result.work.completed_rounds, result.stop_reason
        )
    assert result.effective_options is not None
    effective = replace(
        result.effective_options,
        candidate_count=effective_candidate_count,
        initial_rng_state=initial_rng_state,
        route_options={
            **dict(result.effective_options.route_options or {}),
            "model_type": normalized_model_type,
            "point_candidate_count": requested_point_count,
            "candidate_budget": candidate_budget,
            "model_options": options,
            "sampling_common_options": common_options,
            "sampling_limits_options": dict(sampling_limits_options or {}),
            "sampling_exploration_options": dict(sampling_exploration_options or {}),
        },
    )
    return replace(
        result,
        effective_options=effective,
        initial_rng_state=initial_rng_state,
        initial_designs=(result.initial_designs if initial_model is None else initial_designs),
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
