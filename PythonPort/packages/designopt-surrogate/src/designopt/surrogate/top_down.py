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
import functools
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal, Protocol

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from designopt.core import BottomUpMapping
from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designopt.core.geometry import Box
from designopt.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    CandidateSelection,
    accepted_optimizer_designs,
)
from designopt.surrogate.active_learning import (
    gaussian_misclassification_acquisition,
    uniform_design_box_sampler,
)
from designopt.surrogate.cascade_models import CascadeForwardSurrogate
from designopt.surrogate.gaussian_process import GaussianProcessSurrogate
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _chosen_measure,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluate_measure,
    _existing_rows,
    _initial_evaluation_count,
    _initial_novel_sample,
    _is_final_round,
    _learning_run_options,
    _model_training_data,
    _optional_budget,
    _remaining_evaluations,
    _response_limits,
    _rows_to_evaluate,
    _stable_unique_rows,
    _use_performance,
    _validate_box_sample,
    _validated_evaluation_ledger,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _capture_model_snapshot,
    _resolve_snapshot_policy,
    _RoundHistory,
)
from designopt.surrogate.logging_options import ProgressLog
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import (
    Prediction,
    RetainedPredictionModel,
    SurrogateModel,
    _acquisition_prediction,
    _real_numeric_array,
    select_prediction,
    validate_prediction_batch,
)
from designopt.surrogate.sampling import (
    _candidate_count,
    _region_membership_and_margin,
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
type ConfigurableRegionalSamplingFunction = Callable[..., CandidateSelection | FloatArray]

_MAX_PAIRWISE_DISTANCE_VALUES = 1_000_000


def _minimum_scaled_distance(
    designs: FloatArray,
    training: FloatArray,
    scale: FloatArray,
) -> FloatArray:
    """Return exact nearest-neighbor distances using bounded pairwise blocks.

    Parameters
    ----------
    designs : ndarray of shape (n_designs, n_dimensions)
        Candidate designs.
    training : ndarray of shape (n_training, n_dimensions)
        Retained training designs, with ``n_training >= 1``.
    scale : ndarray of shape (n_dimensions,)
        Positive coordinate divisors.

    Returns
    -------
    ndarray of shape (n_designs,)
        Euclidean distance from each design to its nearest training design, after both
        are divided by ``scale``.

    Notes
    -----
    Nearest-neighbor distance is the distance to the closest retained design. Pairwise
    blocks limit the temporary comparison matrix to about one million values. The
    blocks change only the memory use, not the computed minima.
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


@dataclass(frozen=True, slots=True)
class AcquisitionModel:
    """Expose a fitted model to candidate strategies with latent acquisition uncertainty.

    ``predict`` returns latent uncertainty when the wrapped model provides
    ``predict_latent``. Other predictors keep their ordinary prediction.
    ``design_samples`` and ``measures`` return the retained observations unchanged.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted predictor with readable training arrays.

    Notes
    -----
    Latent uncertainty describes the underlying fitted function and excludes modeled
    observation noise. Response uncertainty also includes that noise.
    Acquisition ranks designs for the next expensive evaluation. A new evaluation
    reduces the uncertainty of the fitted function but not the observation noise, so
    acquisition uses latent uncertainty. ``train_top_down`` passes this object as
    ``request.model``, so a custom strategy that calls ``request.model.predict`` sees
    the same uncertainty as the built-in strategies.
    """

    model: RetainedPredictionModel

    @property
    def design_samples(self) -> FloatArray | None:
        """Return the accepted training designs of the wrapped model, or None.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions) or None
            The wrapped model's ``design_samples``, unchanged. None before fitting.
        """
        return self.model.design_samples

    @property
    def measures(self) -> FloatArray | None:
        """Return the accepted training responses of the wrapped model, or None.

        Returns
        -------
        ndarray of shape (n_samples, n_measures) or None
            The wrapped model's ``measures``, unchanged. None before fitting.
        """
        return self.model.measures

    def predict(self, designs: FloatArray) -> Prediction:
        """Predict query designs with latent uncertainty when the model supports it.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) query designs.

        Returns
        -------
        Prediction
            Query-aligned prediction with its uncertainty quantity name.
        """
        return _acquisition_prediction(self.model, designs)


class CandidateMode(StrEnum):
    """Reason for requesting a new active-learning design."""

    LIMIT = "limit"
    EXPLORATION = "exploration"


class CandidateSampler(Protocol):
    """Generate sample-major (one row per sample) candidate designs inside a box.

    The built-in strategies pass the three arguments by position, so a sampler can name
    its parameters freely. The default is ``uniform_design_box_sampler``.
    """

    def __call__(
        self,
        design_space: Box,
        number_candidates: int,
        rng: np.random.Generator,
        /,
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

    In exploration mode, ``region_lower`` and ``region_upper`` select a response region
    for ``measure_index``. If both are supplied, request the interval. If only upper is
    supplied, request its upper exterior. If only lower is supplied, request its lower
    exterior. Random, line-search, and ``ExplorationCandidateStrategy`` include interval
    boundaries and exclude one-sided boundaries. Optimized acquisition includes
    boundaries through its nonpositive constraint-residual convention.

    If no eligible prediction belongs, random and line-search exploration choose the
    nearest predicted region. Optimized acquisition retains the lowest-objective
    candidate when all eligible candidates violate the region. With eligible candidates
    but no regional member, ``ExplorationCandidateStrategy`` uses ordinary scores. It
    ranks uncertainty or nearest-training distance and records
    ``used_region_fallback=True``. If no eligible candidate remains, it returns an empty
    selection without activating fallback. The selected strategy determines these
    policies.

    Parameters
    ----------
    model : RetainedPredictionModel
        Current fitted model. :func:`train_top_down` passes an :class:`AcquisitionModel`.
    design_space : Box
        Proposal box. Every selected design must lie inside it.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Response limits of this request, one per output. Infinite entries leave a side
        unbounded. A split-limit request keeps only one finite limit.
    iteration : int
        One-based round number.
    mode : CandidateMode
        ``LIMIT`` or ``EXPLORATION``.
    rng : numpy.random.Generator
        Shared random source of the run.
    measure_index : int, optional
        Zero-based output of this request. None means every output.
    region_lower, region_upper : float, optional
        Selected-output region limits. None marks an absent side.
    acquisition_parameters : object, optional
        Current acquisition state of the run.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions), optional
        Coordinates evaluated before this request. Validated and stored read-only.
    allow_repeated_evaluations : bool, default=True
        False asks the strategy to exclude ledger coordinates.

    Raises
    ------
    ValueError
        If ``allow_repeated_evaluations`` is not Boolean or the ledger is malformed.

    Notes
    -----
    Exploration samples both acceptable intervals and rejected exterior regions.
    Learning both sides helps the surrogate distinguish acceptable and rejected designs.
    Region membership uses predictions, which new observations can contradict.

    An acquisition assigns designs scores for their next evaluation. The strategy is a
    function or object supplied by the caller.
    ``train_top_down`` supplies ``model`` as an :class:`AcquisitionModel`, whose ``predict``
    returns latent uncertainty from models that provide ``predict_latent``.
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
            Selected designs, their finite gains when the strategy computes them, and
            optional regional evidence. The trainer validates and evaluates the designs.
            Known coordinates identify previous evaluations without supplying responses.
        """
        ...


class RegionalSamplingFunction(Protocol):
    """Select designs through a regional random, line-search, or acquisition route.

    Limit sampling targets requirement boundaries. Exploration sampling targets a response
    region. Each route uses the Python sampling contract declared by this protocol.
    With both limits, exploration targets the interval. Upper-only requests target the
    upper exterior. Lower-only requests target the lower exterior. This learns acceptable
    and rejected response regions. Random and line-search exploration include interval
    boundaries and exclude one-sided boundaries. Optimized acquisition includes all
    boundaries through nonpositive constraint residuals. For exploration, if no eligible
    candidate belongs, random and line-search routes choose the nearest predicted region.
    Optimized acquisition instead retains the lowest-objective eligible candidate when
    all violate the region.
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
        evaluation_ledger: FloatArray | None = None,
        allow_repeated_evaluations: bool = True,
    ) -> CandidateSelection | FloatArray:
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
        evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None
            Coordinates evaluated before this request. The trainer always passes it.
        allow_repeated_evaluations : bool
            False asks the sampler to exclude ledger coordinates before it ranks candidates.

        Returns
        -------
        CandidateSelection or ndarray of shape (n_candidates, n_dimensions)
            Bounded candidate rows with their evidence: region membership, region
            fallback, acquisition values, and the optimizer result. A bare design matrix
            reports no evidence, so every evidence field becomes None (unavailable).
            For exploration, if no eligible candidate belongs to the region,
            random and line-search routes choose the nearest predicted region.
            Optimized acquisition retains the lowest-objective candidate when all violate the
            region.
            Membership uses model predictions rather than confirmed responses at those new designs.

        Notes
        -----
        Exploration samples exterior regions as well as acceptable intervals.
        These observations help the surrogate distinguish acceptable and rejected designs.
        The ledger lets the sampler replace a known design with a novel one before it
        ranks the pool. Without it, a known winner can hide a novel candidate, and the
        trainer then removes the known row and evaluates nothing.
        """
        ...


@dataclass(frozen=True, slots=True)
class RegionalCandidateStrategy:
    """Adapt a regional sampling workflow to ``CandidateStrategy``.

    Bind route-specific Python options with ``functools.partial`` or a closure;
    the request supplies the evolving model, region, acquisition parameters,
    generator, evaluation ledger, and repetition policy.

    Parameters
    ----------
    sampling_function : RegionalSamplingFunction
        Regional sampler with route options already bound.

    Notes
    -----
    An adapter translates a regional sampler into the common candidate interface.
    functools.partial stores fixed arguments for later calls. A closure is a function
    that retains surrounding local values.
    """

    sampling_function: RegionalSamplingFunction

    def __call__(self, request: CandidateRequest) -> CandidateSelection:
        """Call the regional sampler and return its selection with its evidence unchanged.

        Parameters
        ----------
        request : CandidateRequest
            Current predictor, bounds, selected output, regional acquisition settings,
            evaluation ledger, and repetition policy.

        Returns
        -------
        CandidateSelection
            The sampler's own selection record. A sampler that returns a bare design
            matrix gets a record whose acquisition, membership, fallback, and optimizer
            fields are None, because it reported none of them.

        Raises
        ------
        ValueError
            If the selected output is unavailable or the sampler returns invalid rows.

        Notes
        -----
        Every sampler receives the evaluation ledger and the repetition policy, whatever
        its type. A wrapped sampler, such as a ``functools.partial`` of a maintained
        sampler, therefore keeps its novelty filtering. The adapter does not replace the
        sampler's evidence with neutral values, because a zero gain or a false fallback
        flag would claim facts that the sampler did not report.
        """
        if request.measure_index is None:
            raise ValueError("regional sampling requires a measure_index")
        sample = self.sampling_function(
            request.model,
            request.design_space,
            request.measure_index,
            request.region_lower,
            request.region_upper,
            request.acquisition_parameters,
            rng=request.rng,
            evaluation_ledger=request.evaluation_ledger,
            allow_repeated_evaluations=request.allow_repeated_evaluations,
        )
        selection = (
            sample
            if isinstance(sample, CandidateSelection)
            else CandidateSelection(_real_numeric_array(sample, "sampling_function"))
        )
        designs = selection.designs
        if designs.shape[1] != request.design_space.dimension or (
            designs.shape[0] > 0 and not np.all(request.design_space.classify(designs)[0])
        ):
            raise ValueError("regional sampling returned invalid designs")
        return selection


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

    Parameters
    ----------
    number_directions : int, default=1
        Positive number of directions searched from each start.
    maximum_iterations : int, default=100
        Positive iteration limit of each bounded scalar search.
    vector_norm : float, default=2.0
        Finite norm order, at least 1, used to normalize each direction.
    direction_sampler : DirectionSampler, default=normal_direction_sampler
        Called as ``direction_sampler(number_directions, dimension, rng)``.

    Raises
    ------
    ValueError
        If a count is not a positive integer or ``vector_norm`` is below 1 or not finite.

    Notes
    -----
    An acquisition assigns each design a score for its next evaluation. Each normalized
    direction defines a bounded line search through the starting design. A start is
    replaced only by a point with a strictly larger acquisition, so the result never
    scores below the start.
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
        points = _validate_box_sample(starts, design_space, source="optimizer starts")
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

                    Raises
                    ------
                    ValueError
                        If the acquisition does not return one finite value.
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

    Parameters
    ----------
    request : CandidateRequest
        Request context, including the ledger and the repetition policy.
    candidates : ndarray of shape (n_candidates, n_dimensions)
        Validated sampled pool.
    objective : callable
        Acquisition to maximize; one finite score per row.
    number_selected : int
        Positive maximum number of selected rows and of optimizer starts.
    optimizer : CandidateOptimizer or None
        Optional refinement of the best eligible rows.
    save_candidates : bool
        Store the whole pool and its scores in the selection.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Policy for reported optimizer nonconvergence.
    region_membership : callable, optional
        Region classifier of pool rows. None applies no regional preference.

    Returns
    -------
    CandidateSelection
        Up to ``number_selected`` eligible rows in decreasing score order, with their
        scores, optional pool evidence, the optimizer result, membership labels, and
        ``used_region_fallback``.

    Raises
    ------
    ValueError
        If a score is not finite or misaligned, or the optimizer returns invalid designs.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.

    Notes
    -----
    Remove known coordinates before selecting optimizer starts and final candidates
    when the request disables repetition. Keep full pool scores for saved evidence.
    This prevents a known winner from hiding a lower-scoring novel candidate.
    If region membership is supplied, prefer eligible members of the combined
    sampled/refined pool. Use regional fallback only when that pool has no member.
    """

    def eligible_rows(designs: FloatArray) -> IntArray:
        """Return the indices of rows that may be selected, in pool order.

        Parameters
        ----------
        designs : ndarray of shape (n_rows, n_dimensions)
            Current pool.

        Returns
        -------
        ndarray of int
            Eligible row indices in increasing order.

        Notes
        -----
        When the request disables repeats, remove ledger rows and keep the first copy of
        each distinct row. Otherwise every row is eligible.
        """
        eligible = np.ones(designs.shape[0], dtype=bool)
        if not request.allow_repeated_evaluations and request.evaluation_ledger is not None:
            eligible = ~_existing_rows(designs, request.evaluation_ledger)
        rows = np.flatnonzero(eligible)
        if not request.allow_repeated_evaluations:
            _, unique = np.unique(designs[rows], axis=0, return_index=True)
            rows = rows[np.sort(unique)]
        return rows

    scores = _real_numeric_array(objective(candidates), "objective").reshape(-1)
    if scores.shape != (candidates.shape[0],) or np.any(~np.isfinite(scores)):
        raise ValueError("acquisition must return one finite value per candidate")
    ranked = eligible_rows(candidates)
    optimizer_result = None
    if optimizer is not None and ranked.size:
        # Refine the best eligible rows, then rank the sampled and refined rows together.
        starts = candidates[ranked[np.argsort(-scores[ranked], kind="stable")[:number_selected]]]
        outcome = optimizer(objective, request.design_space, starts, request.rng)
        optimizer_result = outcome if isinstance(outcome, AcquisitionOptimizationResult) else None
        refined = _validate_box_sample(
            accepted_optimizer_designs(
                outcome, request.design_space, nonconvergence=nonconvergence
            ),
            request.design_space,
            source="candidate optimizer",
        )
        refined_scores = _real_numeric_array(objective(refined), "objective").reshape(-1)
        if refined_scores.shape != (refined.shape[0],) or np.any(~np.isfinite(refined_scores)):
            raise ValueError("acquisition returned invalid refined scores")
        candidates = np.vstack((candidates, refined))
        scores = np.concatenate((scores, refined_scores))
        ranked = eligible_rows(candidates)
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
    nonconvergence: str,
) -> None:
    """Validate the pool and selection counts, exploration factor, and nonconvergence policy.

    Parameters
    ----------
    number_candidates, number_selected : int
        Pool size and selection size; both must be positive integers.
    exploration_factor : float
        Nonnegative factor; positive infinity is valid.
    nonconvergence : str
        ``"use_candidate"`` or ``"error"``.

    Raises
    ------
    ValueError
        If a value lies outside its stated domain.
    """
    for name, value in (
        ("number_candidates", number_candidates),
        ("number_selected", number_selected),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if exploration_factor < 0 or np.isnan(exploration_factor):
        raise ValueError("exploration_factor must be nonnegative or positive infinity")
    if nonconvergence not in {"use_candidate", "error"}:
        raise ValueError("nonconvergence must be use_candidate or error")


@dataclass(frozen=True, slots=True)
class LimitCandidateStrategy:
    """Select designs with the largest configured limit-acquisition score.

    The default score subtracts nearest-boundary distance from exploration-scaled
    predictive deviation. Take the largest score across the requested outputs. At the
    default exploration factor zero, bounded outputs favor means nearest a response
    boundary, on either side. A positive factor adds uncertainty; positive infinity
    selects maximum predictive deviation. Outputs without finite limits contribute
    exploration-scaled deviation. At factor zero, their zero scores can dominate negative
    bounded-output scores and produce tied design rankings.

    Parameters
    ----------
    sampler : CandidateSampler, default=uniform_design_box_sampler
        Candidate-pool sampler.
    optimizer : CandidateOptimizer or None, default=None
        Optional refinement of the best eligible candidates.
    number_candidates : int, default=1000
        Positive pool size.
    number_selected : int, default=1
        Positive number of selected designs.
    save_candidates : bool, default=False
        Store the pool and its scores in each selection.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Policy for reported optimizer nonconvergence.
    acquisition_function : callable, default=gaussian_misclassification_acquisition
        Called as ``acquisition_function(prediction, lower, upper, exploration_factor)``.
    exploration_factor : float, default=0.0
        Nonnegative factor; positive infinity is valid.

    Raises
    ------
    ValueError
        If a count, the exploration factor, or the nonconvergence policy is invalid.

    Notes
    -----
    Increasing the factor expands a band around the predicted mean. For a bounded output,
    a positive margin means this band reaches across the nearest response boundary. The
    Gaussian assumption models uncertain responses with normal distributions. This
    default score is a margin, not a misclassification probability. A custom
    acquisition_function defines its own ranking.
    """

    sampler: CandidateSampler = uniform_design_box_sampler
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
            self.nonconvergence,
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

        Raises
        ------
        ValueError
            If the sampler, the prediction, the acquisition, or the optimizer returns
            invalid data.
        RuntimeError
            If ``nonconvergence="error"`` rejects a reported nonconvergence.

        Notes
        -----
        The default acquisition subtracts nearest-boundary distance from
        exploration-scaled deviation. On bounded outputs, factor zero favors means nearest
        a response boundary, on either side. A positive factor expands a band around the
        mean; this is a margin, not a probability. Take the largest output score for each
        design. At zero, unbounded outputs can dominate negative margins. Unbounded outputs
        contribute exploration-scaled deviation. Positive infinity selects only maximum
        deviation.
        """
        candidates = _validate_box_sample(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
            source="candidate sampler",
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

    If both request bounds are supplied, prefer predictions in the interval, including
    its boundaries. If only ``region_upper`` is supplied, prefer predictions strictly
    above it. If only ``region_lower`` is supplied, prefer predictions strictly below it.
    If ``measure_index`` is None, apply no regional restriction. Prefer eligible regional
    members across the combined sampled and refined pool. If eligible candidates exist
    but none belong, rank them by ordinary uncertainty or maximin scores. Record
    ``used_region_fallback=True`` and false regional-membership labels for these returned
    designs. If no eligible candidate remains, return an empty selection without
    activating fallback.

    Parameters
    ----------
    sampler : CandidateSampler, default=uniform_design_box_sampler
        Candidate-pool sampler.
    optimizer : CandidateOptimizer or None, default=None
        Optional refinement of the best eligible candidates.
    number_candidates : int, default=1000
        Positive pool size.
    number_selected : int, default=1
        Positive number of selected designs.
    save_candidates : bool, default=False
        Store the pool and its scores in each selection.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Policy for reported optimizer nonconvergence.

    Raises
    ------
    ValueError
        If a count or the nonconvergence policy is invalid.

    Notes
    -----
    Exterior exploration learns rejected responses as well as acceptable interval responses.
    These observations help the surrogate distinguish the two regions.
    Membership uses predictions; new evaluations can disagree with them.

    Maximin chooses the candidate farthest from its nearest training design.
    A point-prediction model returns means without predictive uncertainty.
    """

    sampler: CandidateSampler = uniform_design_box_sampler
    optimizer: CandidateOptimizer | None = None
    number_candidates: int = 1_000
    number_selected: int = 1
    save_candidates: bool = False
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate"

    def __post_init__(self) -> None:
        _validate_strategy_options(
            self.number_candidates, self.number_selected, 0.0, self.nonconvergence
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

        Raises
        ------
        ValueError
            If ``measure_index`` is set but both region limits are None, or if
            ``region_lower`` exceeds ``region_upper``.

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

        The maximin score of a point-prediction model divides each coordinate by the
        design-space length, or by 1 for a zero-length side, before measuring distance.
        Without uncertainty and without retained training designs, every candidate
        scores 1.
        """
        candidates = _validate_box_sample(
            self.sampler(request.design_space, self.number_candidates, request.rng),
            request.design_space,
            source="candidate sampler",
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
                    # Fixed design-space lengths set the distance scale here; core
                    # select_max_distance rescales by the pooled-point bounding box, and using it
                    # would change the candidates that this route selects.
                    scale = np.where(
                        request.design_space.lengths > 0, request.design_space.lengths, 1.0
                    )
                    scores = _minimum_scaled_distance(designs, training, scale)
            if request.measure_index is not None:
                valid, _ = _region_membership_and_margin(
                    prediction.mean[:, request.measure_index],
                    request.region_lower,
                    request.region_upper,
                )
                eligible = np.ones(designs.shape[0], dtype=bool)
                if not request.allow_repeated_evaluations and request.evaluation_ledger is not None:
                    eligible = ~_existing_rows(designs, request.evaluation_ledger)
                if np.any(valid & eligible):
                    scores[~valid] = -np.finfo(float).max
            return scores

        def region_membership(designs: FloatArray) -> BoolArray:
            """Classify the combined pool before selection uses regional fallback.

            Parameters
            ----------
            designs : ndarray of shape (n_rows, n_dimensions)
                Combined sampled and refined pool.

            Returns
            -------
            ndarray of bool, shape (n_rows,)
                True where the predicted selected response lies in the requested region.

            Notes
            -----
            Predict the selected response for every sampled and refined coordinate and
            apply the package's one membership rule: the closed interval for two limits,
            the open exterior for one limit (see ``sampling._region_membership_and_margin``).
            The selector prefers eligible regional members across the entire pool.
            This prevents separate refinement batches from activating false fallback.
            """
            assert request.measure_index is not None
            mean = validate_prediction_batch(
                request.model.predict(designs), designs.shape[0], request.lower_limits.size
            ).mean[:, request.measure_index]
            membership, _ = _region_membership_and_margin(
                mean, request.region_lower, request.region_upper
            )
            return membership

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

    Parameters
    ----------
    iteration : int
        One-based round number.
    mode : CandidateMode
        ``EXPLORATION`` when the round requested exploration, otherwise ``LIMIT``.
    selected_designs : ndarray of shape (n_evaluated, n_dimensions)
        Designs evaluated in this round, after novelty filtering and budget truncation.
    selected_measures : ndarray of shape (n_evaluated, n_measures)
        Evaluated responses of ``selected_designs``.
    acquisition : ndarray of shape (n_evaluated,)
        Acquisition value of each evaluated design. NaN marks a design whose
        selection rule computed no acquisition value, such as a distance ranking.
    candidate_selections : tuple of CandidateSelection
        Every strategy selection of the round, in request order, with its evidence.
    acquisition_parameters : object, optional
        Acquisition state passed to the requests of this round.
    model_before_update : SurrogateModel or None
        Deep copy of the pre-update model when the snapshot policy keeps it.
    performance, physical_feasibility : ndarray or None
        Bottom-up response groups of the evaluated designs, from the mapping facade.
    mapping_metadata : object, optional
        Bottom-up mapping metadata of the evaluation, from the mapping facade.
    model_parameters_before_update : object or None
        Pre-update parameter snapshot when the snapshot policy keeps it.
    skipped_repeated_evaluations : int, default=0
        Distinct proposals that the evaluation ledger already contained and that the
        round therefore skipped. Zero when repeats are allowed.
    repeated_evaluations : int, default=0
        Evaluated designs that the evaluation ledger already contained. Zero when
        repeats are not allowed.

    Notes
    -----
    NaN, not zero, marks a missing acquisition value. Zero is a valid acquisition value,
    so a zero would claim a score that no rule computed.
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

    ``final_checkpoint`` contains the record of the final round, with its pre-update
    state, when the snapshot policy requests final retention. It remains available
    without a retained trace. The live sink receives exactly one event per round that
    requested proposals, and the event of the final round already carries the same
    snapshot. Metrics-only mode and retain_final=False leave this field unavailable.
    It is also None when no learning round runs.
    ``completed_rounds`` counts rounds that evaluated at least one design and updated
    the model, also when the trace is not retained. A round that requested proposals
    but evaluated none keeps its record in ``iterations`` but does not count.
    ``stop_reason`` names the rule that stopped the run. ``elapsed_seconds`` is the
    wall-clock time of the whole call, including initialization and, for
    :func:`train_top_down_mapping`, initial sampling. It is None only in a record that a
    caller built directly.

    Parameters
    ----------
    model : SurrogateModel or None
        Final model. None when initialization had no novel design.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        All training designs: the initial or resumed rows, then each round's evaluated
        rows.
    measures : ndarray of shape (n_samples, n_outputs)
        Responses paired with ``design_samples``.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Normalized response limits. An omitted lower limit is negative infinity, an
        omitted upper limit is zero, and NaN becomes an infinite absent limit.
    initial_rng_state : mapping
        Random-generator state before the first draw.
    iterations : tuple of TopDownIteration
        Retained round records. Empty when ``retain_trace`` is false.
    design_space : Box or None
        Proposal box.
    initial_designs : ndarray or None
        Initial training designs. :func:`train_top_down` reports the evaluated initial
        rows or a resumed model's training designs; :func:`train_top_down_mapping`
        reports an empty matrix after a resumed model.
    initial_performance, initial_physical_feasibility : ndarray or None
        Initial bottom-up response groups. Only :func:`train_top_down_mapping` sets them;
        None after a resumed model.
    initial_mapping_metadata : object
        Initial bottom-up mapping metadata, from :func:`train_top_down_mapping`.
    measure_choice, model_type, logging_level : str, int, or None
        Mapping-route settings. None in a :func:`train_top_down` result.
    snapshot_policy : ActiveLearningSnapshotPolicy
        Effective retention policy.
    evaluated_rows : int, default=0
        New expensive evaluations, including initialization.
    stop_reason : LearningStopReason
        The rule that stopped the run.
    model_fits : int, default=0
        Initial fit and model updates in this run.
    effective_options : LearningRunOptions or None
        Effective shared stop controls and route options.
    completed_rounds : int, default=0
        Rounds that evaluated at least one design and updated the model.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None
        Distinct known coordinates: the supplied ledger, the training designs, and every
        evaluated design.
    final_checkpoint : TopDownIteration or None
        Record of the final round with its pre-update state.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.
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
    snapshot_policy: ActiveLearningSnapshotPolicy = field(
        default_factory=ActiveLearningSnapshotPolicy
    )
    evaluated_rows: int = 0
    stop_reason: LearningStopReason = LearningStopReason.ITERATIONS_COMPLETED
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    completed_rounds: int = 0
    evaluation_ledger: FloatArray | None = None
    final_checkpoint: TopDownIteration | None = None
    elapsed_seconds: float | None = None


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
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    maximum_no_progress_rounds: int = 1,
    retain_trace: bool = True,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
    logging_level: int | str | None = "info",
    logger: logging.Logger | None = None,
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
        Each strategy receives an :class:`AcquisitionModel` as ``request.model``.
        Its ``predict`` returns latent uncertainty from models that provide
        ``predict_latent``.
    individual_limit_cadence, pure_exploration_cadence : int or inf, optional
        Positive iteration intervals. For limit sampling, infinity disables
        split-limit rounds but retains combined rounds; None disables all limit
        rounds. Exploration supplements limit rounds; infinity/None disable it.
        A round for which the cadences schedule no candidate request is skipped:
        it makes no record and does not count as a round without progress.
    acquisition_parameters_initial : object, optional
        Initial state passed through candidate requests.
    acquisition_parameters_update_function : callable, optional
        Updates acquisition state before proposals on iterations two onward,
        including skipped rounds.
        Receives the current state and upcoming one-based iteration number.
        Budget checks occur first and can prevent an update. There is no final post-round call.
    initial_model : SurrogateModel, optional
        Fitted model whose retained samples replace ``initial_designs``.
        Retained observations can lie outside the current proposal bounds.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models.
        The default keeps metrics only.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS)`` keeps every pre-update
        model. :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost
        of each mode.
    rng : numpy.random.Generator | int | None
        Generator controlling stochastic candidate selection.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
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
    maximum_no_progress_rounds : int, default=1
        Consecutive rounds that request proposals but evaluate no new design. They stop
        the run with ``no_novel_designs``, also in the last round that requests proposals.
    retain_trace : bool, default=True
        Store every TopDownIteration in the result. A record holds the selected designs
        and responses. With ``save_candidates=True`` a built-in strategy also stores its
        pool of ``number_candidates`` rows and scores per request, about
        ``8 * number_candidates * (n_dimensions + 1)`` bytes for each request.
    trace_sink : callable, optional
        Receive each TopDownIteration as its round ends. Set ``retain_trace=False`` to
        stream records without storing them.
    logging_level : int, str, or None, default="info"
        Standard logging level of the progress records, ``"off"``, or ``None``. The run
        reports the start and the end of each round that requests proposals, and the
        completed round count with the stop reason at the end.
    logger : logging.Logger, optional
        Destination logger; defaults to the module logger.
    _record_enricher : callable, optional
        Internal mapping-facade hook that adds complete response channels before
        retention and live streaming. Direct callers normally omit it.

    Returns
    -------
    TopDownActiveLearningResult
        Final model, complete training matrices, normalized limits, initial random number
        generator (RNG) state, effective controls, completed round count, stop reason,
        elapsed wall-clock time, and optionally retained records.

    Raises
    ------
    ValueError
        If controls, sampling/prediction batches or evaluated measures are invalid.
    TypeError
        If ``snapshot_policy`` or ``retain_trace`` has the wrong type.

    Notes
    -----
    Use configured intervals to select combined response limits, individual limits, and
    supplemental exploration. Combine eligible proposals, evaluate actual responses, and
    update the current model. The iteration count, the evaluation budget, the fit
    budget, and the no-progress allowance can each stop the run.
    A round without a scheduled request is not a learning round, so the run skips it.
    Counting it as a round without progress would stop the run with
    ``no_novel_designs`` although no strategy was asked for a design. The last round
    that requests proposals is the final round for snapshots.
    A round that requests proposals but evaluates no new design counts toward
    ``maximum_no_progress_rounds``, also when it is the last such round. The run then
    reports ``no_novel_designs``, as every other trainer does: its last request found
    nothing new, so ``iterations_completed`` would hide that the learning stalled.
    Such a round keeps its record, which shows what was requested, but it does not
    count in ``completed_rounds``, because it changed neither the data nor the model.
    Each record stores NaN as the acquisition value of a design whose strategy
    reported none.

    A factory creates a new model. A callable is a function or object supporting a
    function call.
    Cadence is the interval between the indicated kinds of training rounds. Acquisition
    scores rank proposed designs.
    A snapshot is an independent saved state copy; checkpoints retain such copies at
    selected rounds.
    The trace is the sequence of completed-round records; streaming passes records to a
    caller function as they complete.
    """

    started = time.perf_counter()
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    resolved_snapshot_policy = _resolve_snapshot_policy(snapshot_policy)
    progress = ProgressLog(
        logging.getLogger(__name__) if logger is None else logger, _logging_level(logging_level)
    )
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    effective = _learning_run_options(
        iterations,
        0,
        max_evaluations=max_evaluations,
        maximum_model_fits=maximum_model_fits,
        allow_repeated_evaluations=allow_repeated_evaluations,
        maximum_no_progress_rounds=maximum_no_progress_rounds,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "snapshot_policy": resolved_snapshot_policy,
            "individual_limit_cadence": individual_limit_cadence,
            "pure_exploration_cadence": pure_exploration_cadence,
            "acquisition_parameters_initial": acquisition_parameters_initial,
        },
    )
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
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

    # Initialize: evaluate the novel initial rows and fit, or resume a fitted model.
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        supplied = _real_numeric_array(initial_designs, "initial_designs")
        designs = (
            supplied
            if supplied.shape == (0, design_space.dimension)
            else _validate_box_sample(supplied, design_space, source="initial_designs")
        )
        designs = _eligible_evaluation_rows(designs, known, allow_repeated_evaluations)
        designs = designs[: _initial_evaluation_count(effective, designs.shape[0])]
        if not designs.shape[0]:
            lower, upper = _response_limits(lower_limits, upper_limits)
            return TopDownActiveLearningResult(
                None,
                designs,
                np.empty((0, lower.size)),
                lower,
                upper,
                initial_rng_state,
                (),
                design_space,
                designs,
                stop_reason=LearningStopReason.NO_NOVEL_DESIGNS,
                effective_options=effective,
                evaluation_ledger=known,
                elapsed_seconds=time.perf_counter() - started,
            )
        measures = _evaluate_measure(measure_function, designs)
        model = model_factory().fit(designs, measures)
        evaluated_rows, fits = designs.shape[0], 1
    else:
        designs, measures = _model_training_data(initial_model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")
        model = initial_model
    known = _stable_unique_rows(np.vstack((known, designs)))
    initial_design_data = designs
    lower, upper = _response_limits(lower_limits, upper_limits, measures.shape[1])

    def requests_proposals(round_number: int) -> bool:
        """Return whether the cadences schedule at least one candidate request in a round.

        Parameters
        ----------
        round_number : int
            One-based round number.

        Returns
        -------
        bool
            True when the round calls the limit or the exploration strategy at least once.

        Notes
        -----
        Split-limit and combined-limit rounds both request every output with a finite
        limit, so limit sampling requests something whenever it is enabled and one limit
        is finite. An exploration round requests at least the interval of every output.
        """
        limit_round = individual_limit_cadence is not None and bool(
            np.any(np.isfinite(lower)) or np.any(np.isfinite(upper))
        )
        exploration_round = (
            pure_exploration_cadence is not None
            and round_number % pure_exploration_cadence == 0
            and measures.shape[1] > 0
        )
        return limit_round or exploration_round

    # The last requesting round is the final round when no other stop rule ends the run
    # earlier, so it keeps the final snapshot. Search downward: the scan stops at the
    # first match, usually the last iteration.
    last_requesting_round = next(
        (number for number in range(iterations, 0, -1) if requests_proposals(number)), 0
    )

    history = _RoundHistory[TopDownIteration](
        retain_trace, trace_sink, resolved_snapshot_policy.retain_final
    )
    acquisition_parameters = acquisition_parameters_initial
    no_progress = 0
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows, fits)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        if iteration > 1 and acquisition_parameters_update_function is not None:
            acquisition_parameters = acquisition_parameters_update_function(
                acquisition_parameters, iteration
            )
        # A round without a scheduled request is skipped: no record and no
        # no-progress count, because no strategy was asked for a design.
        if not requests_proposals(iteration):
            continue
        progress.report("Starting iteration %d...", iteration)
        # Every request of this round shares the model, ledger, and acquisition state.
        request = functools.partial(
            CandidateRequest,
            model=AcquisitionModel(model),
            design_space=design_space,
            iteration=iteration,
            rng=generator,
            acquisition_parameters=acquisition_parameters,
            evaluation_ledger=known,
            allow_repeated_evaluations=allow_repeated_evaluations,
        )

        # Select limit candidates. A split-limit round requests each finite limit alone;
        # another limit round requests every bounded output with both of its limits.
        selections: list[CandidateSelection] = []
        if individual_limit_cadence is not None and iteration % individual_limit_cadence == 0:
            # Sample finite upper limits before finite lower limits.
            for measure_index in range(measures.shape[1]):
                if np.isfinite(upper[measure_index]):
                    request_upper = np.full_like(upper, np.inf)
                    request_upper[measure_index] = upper[measure_index]
                    selections.append(
                        limit_selector(
                            request(
                                mode=CandidateMode.LIMIT,
                                lower_limits=np.full_like(lower, -np.inf),
                                upper_limits=request_upper,
                                measure_index=measure_index,
                                region_upper=float(upper[measure_index]),
                            )
                        )
                    )
            for measure_index in range(measures.shape[1]):
                if np.isfinite(lower[measure_index]):
                    request_lower = np.full_like(lower, -np.inf)
                    request_lower[measure_index] = lower[measure_index]
                    selections.append(
                        limit_selector(
                            request(
                                mode=CandidateMode.LIMIT,
                                lower_limits=request_lower,
                                upper_limits=np.full_like(upper, np.inf),
                                measure_index=measure_index,
                                region_lower=float(lower[measure_index]),
                            )
                        )
                    )
        elif individual_limit_cadence is not None:
            for measure_index in range(measures.shape[1]):
                if np.isfinite(lower[measure_index]) or np.isfinite(upper[measure_index]):
                    selections.append(
                        limit_selector(
                            request(
                                mode=CandidateMode.LIMIT,
                                lower_limits=lower,
                                upper_limits=upper,
                                measure_index=measure_index,
                                region_lower=float(lower[measure_index]),
                                region_upper=float(upper[measure_index]),
                            )
                        )
                    )

        # Supplemental exploration requests the interval and each one-sided exterior.
        do_exploration = (
            pure_exploration_cadence is not None and iteration % pure_exploration_cadence == 0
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
                            request(
                                mode=CandidateMode.EXPLORATION,
                                lower_limits=lower,
                                upper_limits=upper,
                                measure_index=measure_index,
                                region_lower=region_lower,
                                region_upper=region_upper,
                            )
                        )
                    )
        for selection in selections:
            if selection.designs.shape[1] != design_space.dimension or not np.all(
                design_space.classify(selection.designs)[0]
            ):
                raise ValueError("candidate strategy returned out-of-bounds or wrong-width designs")

        # Evaluate novel proposals within the budget; decide finality before the update.
        proposed = (
            np.vstack([selection.designs for selection in selections])
            if selections
            else np.empty((0, design_space.dimension))
        )
        # NaN marks a design whose strategy computed no acquisition value.
        acquisition = (
            np.concatenate(
                [
                    np.full(selection.designs.shape[0], np.nan)
                    if selection.acquisition is None
                    else selection.acquisition
                    for selection in selections
                ]
            )
            if selections
            else np.empty(0)
        )
        rows, known_count = _rows_to_evaluate(
            proposed,
            known,
            allow_repeated_evaluations,
            _remaining_evaluations(effective, evaluated_rows),
        )
        proposed, acquisition = proposed[rows], acquisition[rows]
        no_progress = no_progress + 1 if not proposed.shape[0] else 0
        is_final = (
            _is_final_round(
                effective, iteration, no_progress, evaluated_rows, fits, proposed.shape[0]
            )
            or iteration == last_requesting_round
        )
        parameters_before, model_before = _capture_model_snapshot(
            resolved_snapshot_policy, model, iteration, iterations, actual_final=is_final
        )
        if proposed.shape[0]:
            selected_measures = _evaluate_measure(measure_function, proposed, measures.shape[1])
            known = _stable_unique_rows(np.vstack((known, proposed)))
            designs = np.vstack((designs, proposed))
            measures = np.vstack((measures, selected_measures))
            model = model.update(proposed, selected_measures)
            evaluated_rows += proposed.shape[0]
            fits += 1
        else:
            selected_measures = np.empty((0, measures.shape[1]), dtype=float)
        record = TopDownIteration(
            iteration,
            CandidateMode.EXPLORATION if do_exploration else CandidateMode.LIMIT,
            proposed,
            selected_measures,
            acquisition,
            tuple(selections),
            acquisition_parameters,
            model_before,
            model_parameters_before_update=parameters_before,
            skipped_repeated_evaluations=0 if allow_repeated_evaluations else known_count,
            repeated_evaluations=known_count if allow_repeated_evaluations else 0,
        )
        if _record_enricher is not None:
            record = _record_enricher(record)
        history.add(
            record,
            evaluated=bool(proposed.shape[0]),
            has_snapshot=model_before is not None or parameters_before is not None,
        )
        progress.report("Done with iteration %d!", iteration)
        # The allowance applies in every round, including the last requesting round.
        if no_progress >= maximum_no_progress_rounds:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break
    progress.report("Completed %d rounds; %s", history.completed_rounds, stop_reason)
    return TopDownActiveLearningResult(
        model,
        designs,
        measures,
        lower,
        upper,
        initial_rng_state,
        tuple(history.records),
        design_space,
        initial_design_data,
        snapshot_policy=resolved_snapshot_policy,
        evaluated_rows=evaluated_rows,
        stop_reason=stop_reason,
        model_fits=fits,
        effective_options=effective,
        completed_rounds=history.completed_rounds,
        evaluation_ledger=known,
        final_checkpoint=history.final_checkpoint,
        elapsed_seconds=time.perf_counter() - started,
    )


def _configured_regional_strategy(
    function: ConfigurableRegionalSamplingFunction,
    common_options: Mapping[str, object],
    route_options: Mapping[str, object],
) -> RegionalCandidateStrategy:
    """Bind the merged sampling options to a regional sampler and adapt it to a strategy.

    Parameters
    ----------
    function : ConfigurableRegionalSamplingFunction
        Regional sampler called with the request arguments and the merged options.
    common_options, route_options : mapping
        Keyword options for every route and for this route only.

    Returns
    -------
    RegionalCandidateStrategy
        Strategy that calls ``function`` with the request arguments and the merged options.

    Notes
    -----
    Regional options replace common options with the same name. The new dictionary
    copies entries, but nested lists, arrays, and objects remain shared with the caller.
    This is a shallow copy. Each call passes the request arguments, the generator, the
    evaluation ledger, and the repetition policy together with these options.
    An option that repeats one of these keywords raises ``TypeError``.
    """
    options = {**common_options, **route_options}

    def sample(*arguments: object, **keywords: object) -> CandidateSelection | FloatArray:
        """Call the regional sampler with the request arguments and the bound options.

        Parameters
        ----------
        *arguments : object
            Positional request arguments: model, box, output index, limits, and state.
        **keywords : object
            Request keywords: generator, evaluation ledger, and repetition policy.

        Returns
        -------
        CandidateSelection or ndarray
            The sampler result, unchanged.
        """
        return function(*arguments, **options, **keywords)

    return RegionalCandidateStrategy(sample)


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
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    logging_level: int | str | None = "info",
    logger: logging.Logger | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    maximum_no_progress_rounds: int = 1,
    retain_trace: bool = True,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
) -> TopDownActiveLearningResult:
    """Train top-down directly from a bottom-up mapping and design bounds.

    This function provides the high-level top-down
    active-learning workflow. The lower-level :func:`train_top_down` remains available
    for callers that already have a scalar measure callback, initial designs, and
    candidate strategies.

    Option bundles are mappings. Common sampling options are
    merged with route-specific options, with route-specific values taking precedence.
    Implementation-specific model and sampler keyword arguments therefore remain
    available without weakening type and shape validation.

    Parameters
    ----------
    bottom_up_mapping : callable
        Maps sample-major (one row per sample) designs to performance and physical-feasibility data.
    design_space_lower, design_space_upper : ndarray of shape (n_dimensions,)
        Finite design bounds.
    lower_limits, upper_limits : array_like, optional
        Limits for the selected measure columns.
    point_candidate_count : int or None, default=None
        Default point-model candidates per route. Omission requests 1000 random
        candidates. Larger pools, such as one million candidates, require
        an explicit request. Acquisition state overrides it. Each route stores about
        ``8 * point_candidate_count * (4 * n_dimensions + 8)`` bytes while it ranks
        its pool.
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
        disables that route. A round that neither cadence schedules is skipped without
        a record, as in :func:`train_top_down`.
    acquisition_parameters_initial : object, optional
        Initial acquisition state passed to both regional routes.
        For Gaussian defaults, omission supplies exploration factor 0.5 to the limit sampler.
        Regional Gaussian exploration ignores this state and maximizes pure predictive uncertainty.
        For point defaults, the state specifies a positive candidate count for both random samplers.
        Omission requests ``point_candidate_count``, or 1000 candidates.
        A mapping can supply ``ExplorationFactor`` or ``NumberOfCandidates`` for the respective
        default route.
        Custom samplers or strategies define their own acquisition-state meanings.
    acquisition_parameters_update_function : callable, optional
        Callback updating acquisition state before proposals on iterations two onward,
        including rounds that request no proposal.
        Receives the current state and upcoming one-based iteration number, with configured keyword
        options.
        Budget checks occur first and can prevent an update. There is no final post-round call.
    acquisition_parameters_update_options : mapping, optional
        Keyword arguments forwarded to the acquisition-state update callback.
    sampling_common_options : mapping, optional
        Base options merged into both regional sampling calls. The merged options must
        not repeat a keyword that the workflow passes: ``rng``, ``evaluation_ledger``,
        or ``allow_repeated_evaluations``. A repeated keyword raises ``TypeError``.
    sampling_limits_function : ConfigurableRegionalSamplingFunction, optional
        Limit-boundary sampler overriding the model-family default. Every sampler
        receives the keywords ``rng``, ``evaluation_ledger``, and
        ``allow_repeated_evaluations``. It returns a ``CandidateSelection`` with its
        evidence, or a bare design matrix that reports no evidence.
    sampling_limits_options : mapping, optional
        Route-specific options overriding common options for limit sampling.
    sampling_exploration_function : ConfigurableRegionalSamplingFunction, optional
        Regional exploration sampler overriding the model-family default. It follows
        the call and return contract of ``sampling_limits_function``.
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
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models.
        The default keeps metrics only.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS)`` keeps every pre-update
        model. :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost
        of each mode.
    logging_level : int, str, or None, default="info"
        Standard logging level, ``"off"``, or ``None``. The run reports initial sampling,
        the start and end of each round that requests proposals, and the completed round
        count with the stop reason.
    logger : logging.Logger, optional
        Destination logger.
    rng : numpy.random.Generator | int | None
        Generator controlling every stochastic stage.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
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
    maximum_no_progress_rounds : int, default=1
        Consecutive rounds that request proposals but evaluate no new design. They stop
        the run with ``no_novel_designs``, also in the last round that requests proposals.
    retain_trace : bool, default=True
        Store every TopDownIteration, with its bottom-up channels and metadata, in the
        result. :func:`train_top_down` states the trace size.
    trace_sink : callable, optional
        Receives TopDownIteration records with all available bottom-up channels and
        metadata, including when retain_trace=False.

    Returns
    -------
    TopDownActiveLearningResult
        Model, full training data, enriched bottom-up traces, normalized options,
        the initial random number generator (RNG) state, the stop reason, and the
        elapsed wall-clock time of the whole call, including initial sampling.

    Raises
    ------
    ValueError
        If initialization, controls or collaborator outputs violate the input and result rules.
    TypeError
        If merged sampling options repeat a workflow keyword, or a control has the wrong
        type.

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
    An explicit ``point_candidate_count`` replaces that request; supplied acquisition state takes
    precedence over it.

    Each regional sampler returns its selection evidence, and each round record keeps it in
    ``candidate_selections``: region membership and fallback for exploration, and the
    acquisition value and optimizer result for the optimized routes. The random routes
    rank by distance and compute no acquisition value, so their rows store NaN in
    ``TopDownIteration.acquisition``.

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

    started = time.perf_counter()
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
    evaluation_budget = _optional_budget(max_evaluations, "max_evaluations")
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
    if random_limit or random_exploration:
        # Reject an invalid random-route candidate count before physical initialization.
        effective_candidate_count = _candidate_count(
            default_parameters
            if acquisition_parameters_initial is None
            else acquisition_parameters_initial
        )

    progress = ProgressLog(
        logging.getLogger(__name__) if logger is None else logger, _logging_level(logging_level)
    )
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
    options = {} if model_options is None else dict(model_options)
    configured_factory = functools.partial(
        default_factory if model_factory is None else model_factory, **options
    )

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
        """Attach complete bottom-up channels before retention or streaming.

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
        if evaluation_budget is not None:
            number_initial_evaluations = min(number_initial_evaluations, evaluation_budget)
        if number_initial_evaluations == 0:
            raise ValueError("initialization requires an evaluation")
        region = _initial_region(new_model_initial_region, design_space).grown(
            design_space, new_model_initial_region_growth
        )
        initial_options = {} if initial_sampling_options is None else dict(initial_sampling_options)
        progress.report("Performing initial top-down sampling")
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
    updater = (
        None
        if acquisition_parameters_update_function is None
        else functools.partial(
            acquisition_parameters_update_function,
            **dict(acquisition_parameters_update_options or {}),
        )
    )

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
        maximum_no_progress_rounds=maximum_no_progress_rounds,
        retain_trace=retain_trace,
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
        snapshot_policy=snapshot_policy,
        rng=generator,
        logging_level=logging_level,
        logger=logger,
    )

    initial_evaluation = initial_evaluation_data if initial_model is None else None
    assert result.effective_options is not None
    effective = replace(
        result.effective_options,
        candidate_count=effective_candidate_count,
        initial_rng_state=initial_rng_state,
        route_options={
            **dict(result.effective_options.route_options or {}),
            "model_type": normalized_model_type,
            "point_candidate_count": requested_point_count,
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
        # Time the whole facade call: initial sampling runs before train_top_down starts.
        elapsed_seconds=time.perf_counter() - started,
    )
