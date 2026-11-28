# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Train surrogates by selecting designs near response limits and in exploration regions.

Candidate strategies receive the current model, domain, limits, and known designs.
Configured iteration intervals select combined limits, individual limits, and supplemental
exploration.
Accepted designs receive bottom-up evaluations before model updates.

An acquisition assigns each proposed design a score for the next evaluation.
A candidate strategy is a caller-supplied function or object that selects designs from
the current request.
"""

from __future__ import annotations

import copy
import functools
import inspect
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from designoptpy.core import BottomUpMapping
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    CandidateSelection,
    accepted_optimizer_designs,
)
from designoptpy.surrogate.active_learning import (
    gaussian_straddle_acquisition,
    uniform_design_box_sampler,
)
from designoptpy.surrogate.cascade_models import CascadeForwardSurrogate
from designoptpy.surrogate.gaussian_process import GaussianProcessSurrogate
from designoptpy.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _canonical_measure_choice,
    _chosen_measure,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluate_measure,
    _existing_rows,
    _first_occurrence_mask,
    _initial_evaluation_count,
    _initial_sample,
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
from designoptpy.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _resolve_snapshot_policy,
    _RoundHistory,
)
from designoptpy.surrogate.model_protocols import (
    MeasureSelection,
    Prediction,
    RetainedPredictionModel,
    SurrogateModel,
    _acquisition_prediction,
    _real_numeric_array,
    _selected_mean,
    _training_matrices,
    predict_measures,
    validate_prediction_batch,
)
from designoptpy.surrogate.sampling import (
    _candidate_count,
    _region_membership_and_margin,
    default_candidate_count,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_optimal_acquisition,
    sample_limit_random,
)

_LOGGER = logging.getLogger(__name__)

type MeasureFunction = Callable[[FloatArray], FloatArray]
type ModelFactory = Callable[[], SurrogateModel]
type AcquisitionFunction = Callable[[FloatArray], FloatArray]
type LimitAcquisitionFunction = Callable[[Prediction, FloatArray, FloatArray, float], FloatArray]
type ConfigurableModelFactory = Callable[..., SurrogateModel]
type ConfigurableRegionalSamplingFunction = Callable[..., CandidateSelection | FloatArray]
# The canonical names of the two model families of train_top_down_mapping; DesignOptRs uses
# the same names.
type TopDownModelType = Literal["gaussian", "point-prediction"]
# Called as function(measures, lower_limits, upper_limits) before every top-down fit.
type TrainingWeightFunction = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]

_MAX_PAIRWISE_DISTANCE_VALUES = 1_000_000


def _require_sample_weight_support(model: SurrogateModel) -> None:
    """Check that a model's ``fit`` accepts the keyword ``sample_weight``.

    Parameters
    ----------
    model : SurrogateModel
        New or resumed top-down model.

    Returns
    -------
    None
        The check passes without a change.

    Raises
    ------
    TypeError
        If the signature of ``model.fit`` has no parameter named ``sample_weight``.

    Notes
    -----
    The rule reads only the signature, so it runs before any expensive evaluation. A
    model whose ``fit`` takes ``sample_weight`` but forwards it to a collaborator, such
    as the estimator of ``SklearnRegressorSurrogate``, can still reject the weights later,
    inside the fit.
    """
    if "sample_weight" not in inspect.signature(model.fit).parameters:
        raise TypeError(
            "training_weight_function requires a model whose fit accepts sample_weight; "
            f"{type(model).__name__} does not"
        )


def _training_weights(
    function: TrainingWeightFunction,
    measures: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Compute the observation weights of one top-down fit.

    Parameters
    ----------
    function : TrainingWeightFunction
        Caller weight rule, called as ``function(measures, lower, upper)``.
    measures : ndarray of shape (n_rows, n_measures)
        Selected measures of the fit rows, in fit order. Signed infinity marks a
        rejected design.
    lower, upper : ndarray of shape (n_measures,)
        Normalized limits: a missing lower limit is ``-inf``, a missing upper limit is
        ``+inf``.

    Returns
    -------
    ndarray of shape (n_rows,)
        One float64 weight per fit row. A row with a nonfinite measure has the weight
        zero. The model checks the other values.

    Raises
    ------
    ValueError
        If the result is not real numeric, or does not hold one weight per fit row.

    Notes
    -----
    The function receives copies, so changing them does not change the run. The fit
    leaves a row with an infinite measure out, so the weight of that row has no effect.
    Its weight is set to zero, because a weight rule need not handle infinite measures
    (``inf - inf`` is NaN) and some models check every supplied weight.
    """
    weights = _real_numeric_array(
        function(measures.copy(), lower.copy(), upper.copy()), "training_weight_function"
    )
    n_rows = measures.shape[0]
    if weights.shape not in {(n_rows,), (n_rows, 1)}:
        raise ValueError("training_weight_function must return one weight per fit row")
    weights = weights.reshape(n_rows).copy()
    weights[~np.all(np.isfinite(measures), axis=1)] = 0.0
    return weights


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
    ``predict_latent_selected`` and ``predict_selected`` return the same prediction for
    selected outputs only; a wrapped model with ``predict_latent_selected`` then computes
    only those outputs. ``predict_mean`` forwards the mean-only capability and the
    output selection of a wrapped model that provides ``predict_mean``.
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

        No call-time inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions) or None
            The wrapped model's ``design_samples``, unchanged. None before fitting.
        """
        return self.model.design_samples

    @property
    def measures(self) -> FloatArray | None:
        """Return the accepted training responses of the wrapped model, or None.

        No call-time inputs.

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

    def predict_mean(
        self, designs: FloatArray, measure_index: MeasureSelection = None
    ) -> Prediction:
        """Predict the means of all or selected outputs for a caller that reads only means.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) query designs.
        measure_index : int, sequence of int, Boolean vector, or None, optional
            Zero-based output selection with the rules of ``select_prediction``. None (the
            default) predicts every output.

        Returns
        -------
        Prediction
            Query-aligned prediction of the selected outputs. The wrapped model's
            ``predict_mean`` result when the model provides it; its standard deviations are
            then None. Otherwise a prediction with the means of :meth:`predict`; the caller
            ignores its standard deviations.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch or the selection is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        The wrapper forwards the mean-only capability and the selection, so the regional
        samplers and the region checks of ``train_top_down`` skip the uncertainty step of a
        Gaussian process and the outputs that they do not read.

        A wrapped model without ``predict_mean`` gets the selected route of
        :meth:`predict_selected`, which uses ``predict_latent_selected`` when the model
        provides it. A model without both latent capabilities (``predict_latent`` and
        ``predict_latent_selected``) has the means of its own ``predict`` here. Its
        ``predict_selected``, when present, then computes only the selected outputs.
        """
        model = self.model
        predict_mean = getattr(model, "predict_mean", None)
        if predict_mean is not None:
            forwarded: Prediction = (
                predict_mean(designs)
                if measure_index is None
                else predict_mean(designs, measure_index)
            )
            return forwarded
        has_latent = (
            getattr(model, "predict_latent", None) is not None
            or getattr(model, "predict_latent_selected", None) is not None
        )
        if measure_index is not None and not has_latent:
            return predict_measures(model, designs, measure_index)
        return _acquisition_prediction(model, designs, measure_index)

    def predict_latent_selected(
        self, designs: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Predict only the selected outputs with latent uncertainty when supported.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) query designs.
        measure_index : int, sequence of int, Boolean vector, or None
            Zero-based output selection with the rules of ``select_prediction``.

        Returns
        -------
        Prediction
            Query-aligned prediction of the selected outputs, with the uncertainty kind
            of :meth:`predict`.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch or the selection is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        A wrapped model that provides ``predict_latent_selected`` computes only the
        selected outputs. Other models predict every output, and this method selects the
        columns. This method lets acquisition routes that score one output skip the work
        of the other outputs.
        """
        return _acquisition_prediction(self.model, designs, measure_index)

    def predict_selected(self, designs: FloatArray, measure_index: MeasureSelection) -> Prediction:
        """Predict only the selected outputs, as :meth:`predict` would select them.

        ``predict_measures`` calls this method; the mean-only queries of one output call
        :meth:`predict_mean` instead. It returns the same prediction as
        :meth:`predict_latent_selected`, because :meth:`predict` of this wrapper already
        uses latent uncertainty.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) query designs.
        measure_index : int, sequence of int, Boolean vector, or None
            Zero-based output selection with the rules of ``select_prediction``.

        Returns
        -------
        Prediction
            Query-aligned prediction of the selected outputs.

        Raises
        ------
        ValueError
            If the wrapped model returns a malformed batch or the selection is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.
        """
        return _acquisition_prediction(self.model, designs, measure_index)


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
    for ``measure_index``. If both are supplied, the request targets the interval. If
    only upper is supplied, it targets the upper exterior. If only lower is supplied, it
    targets the lower exterior. Every built-in exploration route, including optimized
    acquisition, includes interval boundaries and excludes one-sided boundaries.

    If no eligible prediction belongs, random and line-search exploration choose the
    nearest predicted region. Optimized acquisition retains the lowest-objective
    candidate when no eligible candidate is in the region. With eligible candidates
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
    A request carries no acquisition state. Each strategy or sampler owns its settings,
    such as a candidate count or an exploration factor.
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
    evaluation_ledger: FloatArray | None = None
    allow_repeated_evaluations: bool = True

    def __post_init__(self) -> None:
        """Validate repetition context and keep known coordinates immutable.

        No call-time inputs.

        Exact finite rows identify already evaluated designs. The ledger contains
        coordinates without responses; it cannot replace the model's fitting data.

        Returns
        -------
        None
            No return value.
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
    and rejected response regions. Every built-in exploration route includes interval
    boundaries and excludes one-sided boundaries. For exploration, if no eligible
    candidate belongs, random and line-search routes choose the nearest predicted region.
    Optimized acquisition instead retains the lowest-objective eligible candidate when
    none is in the region.

    The trainer passes no acquisition state. A sampler owns its settings, such as the
    ``acquisition_parameters`` of the built-in samplers, and the caller binds them as
    keyword options.
    """

    def __call__(
        self,
        model: RetainedPredictionModel,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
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
            Every built-in route includes interval boundaries and excludes one-sided
            boundaries.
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
            Optimized acquisition retains the lowest-objective candidate when none is in
            the region.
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

    Bind route-specific Python options, including the sampler's own
    ``acquisition_parameters``, with ``functools.partial`` or a closure; the request
    supplies the evolving model, region, generator, evaluation ledger, and repetition
    policy.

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
            Current predictor, bounds, selected output, region, evaluation ledger, and
            repetition policy.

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
        sampler's evidence with neutral values. A zero gain or a false fallback flag would
        claim facts that the sampler did not report.
        """
        if request.measure_index is None:
            raise ValueError("regional sampling requires a measure_index")
        sample = self.sampling_function(
            request.model,
            request.design_space,
            request.measure_index,
            request.region_lower,
            request.region_upper,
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
        """Validate direction-search budgets and vector norm order.

        No call-time inputs.

        The method reads ``number_directions``, ``maximum_iterations``, and
        ``vector_norm``. Direction and iteration counts are positive non-Boolean
        integers. The vector norm order is finite and at least one. These settings bound
        line-search work; they do not certify that a response boundary occurs on any
        sampled direction.

        Returns
        -------
        None
            No return value.
        """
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
        The method copies collaborator directions and scales them by their largest
        magnitude before it takes a norm. This keeps huge and tiny finite rays
        equivalent and preserves callback buffers. It intersects the normalized ray with
        the box and minimizes negative gain.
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
    When the request disables repetition, the function removes known coordinates before
    it selects optimizer starts and final candidates. It keeps full pool scores for
    saved evidence. This prevents a known winner from hiding a lower-scoring novel
    candidate. If region membership is supplied, the function prefers eligible members
    of the combined sampled/refined pool. It uses regional fallback only when that pool
    has no member.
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
        When the request disables repeats, the function removes ledger rows and keeps the
        first copy of each distinct row. Otherwise every row is eligible.
        """
        if request.allow_repeated_evaluations:
            return np.arange(designs.shape[0])
        # The first copy of a ledger row is removed with all its copies, so taking
        # first copies before the ledger test keeps the same rows.
        eligible = _first_occurrence_mask(designs)
        if request.evaluation_ledger is not None:
            eligible[eligible] = ~_existing_rows(designs[eligible], request.evaluation_ledger)
        return np.flatnonzero(eligible)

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
) -> str:
    """Validate the pool and selection counts, exploration factor, and nonconvergence policy.

    Parameters
    ----------
    number_candidates, number_selected : int
        Pool size and selection size; both must be positive integers.
    exploration_factor : float
        Nonnegative factor; positive infinity is valid.
    nonconvergence : str
        ``"use_candidate"`` or ``"error"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    str
        The canonical nonconvergence policy.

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
    return parse_choice(nonconvergence, ("use_candidate", "error"), name="nonconvergence")


@dataclass(frozen=True, slots=True)
class LimitCandidateStrategy:
    """Select designs with the largest configured limit-acquisition score.

    The default score subtracts nearest-boundary distance from exploration-scaled
    predictive deviation. The strategy takes the largest score across the requested
    outputs. At the default exploration factor zero, bounded outputs favor means nearest a response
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
    acquisition_function : callable, default=gaussian_straddle_acquisition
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
    acquisition_function: LimitAcquisitionFunction = gaussian_straddle_acquisition
    exploration_factor: float = 0.0

    def __post_init__(self) -> None:
        """Validate acquisition sampling and nonconvergence controls.

        No call-time inputs.

        The method reads ``number_candidates``, ``number_selected``,
        ``exploration_factor``, and ``nonconvergence``. Counts are positive non-Boolean
        integers. Exploration is
        nonnegative or positive infinity; NaN is invalid. Nonconvergence uses the
        use_candidate or error policy. Validation preserves that explicit policy without
        claiming later local acquisition optimization converges.

        Returns
        -------
        None
            No return value.
        """
        object.__setattr__(
            self,
            "nonconvergence",
            _validate_strategy_options(
                self.number_candidates,
                self.number_selected,
                self.exploration_factor,
                self.nonconvergence,
            ),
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
            Largest eligible gains, including eligible optimizer refinements. When
            repeats are disabled, the strategy removes known rows before truncation.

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
        mean; this is a margin, not a probability. The strategy takes the largest output
        score for each design. At zero, unbounded outputs can dominate negative margins.
        Unbounded outputs contribute exploration-scaled deviation. Positive infinity
        selects only maximum deviation.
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
            lower = request.lower_limits
            upper = request.upper_limits
            if request.measure_index is None:
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs),
                    designs.shape[0],
                    request.lower_limits.size,
                )
            else:
                # Predict only the requested output when the model supports it.
                index = request.measure_index
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs, index), designs.shape[0], 1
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
            self.nonconvergence,
        )


@dataclass(frozen=True, slots=True)
class ExplorationCandidateStrategy:
    """Select maximum uncertainty, with maximin distance as a point-model fallback.

    If both request bounds are supplied, the strategy prefers predictions in the
    interval, including its boundaries. If only ``region_upper`` is supplied, it prefers
    predictions strictly above it. If only ``region_lower`` is supplied, it prefers
    predictions strictly below it. If ``measure_index`` is None, it applies no regional
    restriction. It prefers eligible regional members across the combined sampled and
    refined pool. If eligible candidates exist but none belong, it ranks them by
    ordinary uncertainty or maximin scores. It records ``used_region_fallback=True`` and
    false regional-membership labels for these returned designs. If no eligible
    candidate remains, it returns an empty selection without activating fallback.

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
        """Validate regional candidate counts and nonconvergence controls.

        No call-time inputs.

        The method reads ``number_candidates``, ``number_selected``, and
        ``nonconvergence``. Counts are positive non-Boolean integers. Nonconvergence
        uses the use_candidate
        or error policy. The shared validator uses zero exploration for this strategy;
        construction does not run the candidate optimizer.

        Returns
        -------
        None
            No return value.
        """
        object.__setattr__(
            self,
            "nonconvergence",
            _validate_strategy_options(
                self.number_candidates, self.number_selected, 0.0, self.nonconvergence
            ),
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
            With eligible candidates but no regional member, the selection holds the
            ordinary score winners and records ``used_region_fallback=True``. An empty
            eligible pool returns no designs without activating fallback.

        Raises
        ------
        ValueError
            If ``measure_index`` is set but both region limits are None, or if
            ``region_lower`` exceeds ``region_upper``.

        Notes
        -----
        If both request bounds are supplied, the strategy prefers the interval, including
        its boundaries.
        If only ``region_upper`` is supplied, it prefers predictions strictly above it.
        If only ``region_lower`` is supplied, it prefers predictions strictly below it.
        If ``measure_index`` is None, it applies no regional restriction.
        It prefers members across the combined sampled and refined pool.
        If eligible candidates exist but none belong, it ranks them by uncertainty or
        maximin distance.
        If no eligible candidate remains, it returns an empty selection without
        activating fallback.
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
            if request.measure_index is None:
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs),
                    designs.shape[0],
                    request.lower_limits.size,
                )
            else:
                # Predict only the requested output when the model supports it.
                prediction = validate_prediction_batch(
                    _acquisition_prediction(request.model, designs, request.measure_index),
                    designs.shape[0],
                    1,
                )
            if prediction.standard_deviation is not None:
                if request.measure_index is None:
                    scores = np.max(prediction.standard_deviation, axis=1)
                else:
                    scores = prediction.standard_deviation[:, 0].copy()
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
                    prediction.mean[:, 0],
                    request.region_lower,
                    request.region_upper,
                )
                # The penalty can change scores only when the rows mix members and
                # nonmembers, so the ledger test runs only then (never for one row).
                if np.any(valid) and not np.all(valid):
                    eligible = np.ones(designs.shape[0], dtype=bool)
                    if (
                        not request.allow_repeated_evaluations
                        and request.evaluation_ledger is not None
                    ):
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
            The function predicts the selected response for every sampled and refined
            coordinate and applies the package's one membership rule: the closed
            interval for two limits, the open exterior for one limit (see
            ``sampling._region_membership_and_margin``).
            The selector prefers eligible regional members across the entire pool.
            This prevents separate refinement batches from activating false fallback.
            """
            assert request.measure_index is not None
            # Predict only the mean of the selected output, as fast as the model allows.
            mean = _selected_mean(request.model, designs, request.measure_index)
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
        Evaluated responses of ``selected_designs``, as the mapping returned them. A
        signed infinite value marks a rejected design, which the model update left out.
    acquisition : ndarray of shape (n_evaluated,)
        Acquisition value of each evaluated design. NaN marks a design whose
        selection rule computed no acquisition value, such as a distance ranking.
    candidate_selections : tuple of CandidateSelection
        Every strategy selection of the round, in request order, with its evidence.
    model_before_update : SurrogateModel or None
        Deep copy of the pre-update model when the snapshot policy keeps the update of
        this round. None in a round without an update.
    performance, physical_feasibility : ndarray or None
        Bottom-up performance and physical feasibility measures of the evaluated
        designs, from the mapping facade.
    response_metadata : object, optional
        Response metadata of the evaluation, from the mapping facade.
    model_parameters_before_update : object or None
        Pre-update parameter snapshot when the snapshot policy keeps the update of this
        round. None in a round without an update.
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
    model_before_update: SurrogateModel | None = None
    performance: FloatArray | None = None
    physical_feasibility: FloatArray | None = None
    response_metadata: object = None
    model_parameters_before_update: object | None = None
    skipped_repeated_evaluations: int = 0
    repeated_evaluations: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class TopDownActiveLearningResult(ImmutableArrayRecord):
    """Trained model, full data, initialization data, options, and iterations.

    ``final_checkpoint`` contains the record of the final model update, with its
    pre-update state, when the snapshot policy requests final retention, as the default
    full-model policy does. It remains available without a retained trace. Metrics-only
    mode and ``retain_final=False`` leave this field unavailable. It is also None when
    no update runs.

    The live sink receives exactly one event per round that requested proposals. When
    the iteration count or the budget makes the final update known in advance, its event
    already carries the same snapshot. Rounds without a novel design can follow the
    final update. A sparse policy then keeps its pending pre-update state, and
    ``final_checkpoint`` is a copy of its record with that state. The record in
    ``iterations`` and the event keep the cadence decision.

    ``completed_rounds`` counts rounds that evaluated at least one design and updated
    the model, also when the trace is not retained. A round that requested proposals
    but evaluated none keeps its record in ``iterations`` but does not count. The run
    continues after it unless ``stop_without_progress`` is true.
    ``proposal_rounds`` counts every round that called at least one candidate strategy,
    also when the trace is not retained. It includes the rounds that evaluated nothing.
    It excludes the rounds that the cadences skip, because such a round calls no
    strategy and makes no record. With ``retain_trace=True`` it therefore equals
    ``len(iterations)``, and ``proposal_rounds - completed_rounds`` is the number of
    requesting rounds that found no novel design.
    ``stop_reason`` names the rule that stopped the run.
    ``elapsed_seconds`` is the wall-clock time of the whole call, including
    initialization and, for :func:`train_top_down_mapping`, initial sampling. It is None
    only in a record that a caller built directly.

    Parameters
    ----------
    model : SurrogateModel or None
        Final model. None when :func:`train_top_down` received no initial design.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Training designs that the final model fitted, read from the model: the initial
        or resumed rows, then each round's evaluated rows. A design whose response is
        infinite (a rejected design) is in the records and the ledger, not here.
    measures : ndarray of shape (n_samples, n_outputs)
        Finite responses paired with ``design_samples``.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Normalized response limits. An omitted lower limit is negative infinity, an
        omitted upper limit is positive infinity, and NaN becomes an infinite absent
        limit.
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
        Initial bottom-up performance and physical feasibility measures. Only
        :func:`train_top_down_mapping` sets them;
        None after a resumed model.
    initial_response_metadata : object
        Initial response metadata, from :func:`train_top_down_mapping`.
    measure_choice, model_type : str, int, or None
        Mapping-route settings, ``measure_choice`` in its canonical form (for example
        ``"physical-feasibility"``). None in a :func:`train_top_down` result.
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
    proposal_rounds : int, default=0
        Rounds that called at least one candidate strategy, with or without a novel
        design. Zero when the run received no initial design.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions) or None
        Distinct known coordinates: the training designs and every design evaluated in
        this run.
    final_checkpoint : TopDownIteration or None
        Record of the final model update with its pre-update state.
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
    initial_response_metadata: object = None
    measure_choice: str | int | None = None
    model_type: TopDownModelType | None = None
    snapshot_policy: ActiveLearningSnapshotPolicy = field(
        default_factory=ActiveLearningSnapshotPolicy
    )
    evaluated_rows: int = 0
    stop_reason: LearningStopReason = LearningStopReason.ITERATIONS_COMPLETED
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    completed_rounds: int = 0
    proposal_rounds: int = 0
    evaluation_ledger: FloatArray | None = None
    final_checkpoint: TopDownIteration | None = None
    elapsed_seconds: float | None = None


def train_top_down(
    model_factory: ModelFactory,
    measure_function: MeasureFunction,
    initial_designs: FloatArray,
    design_space: Box,
    *,
    lower_limits: ArrayLike | None = None,
    upper_limits: ArrayLike | None = None,
    iterations: int = 30,
    limit_strategy: CandidateStrategy | None = None,
    exploration_strategy: CandidateStrategy | None = None,
    individual_limit_cadence: int | float | None = 3,
    pure_exploration_cadence: int | float | None = None,
    initial_model: SurrogateModel | None = None,
    training_weight_function: TrainingWeightFunction | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    stop_without_progress: bool = False,
    retain_trace: bool = True,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
    _record_enricher: Callable[[TopDownIteration], TopDownIteration] | None = None,
) -> TopDownActiveLearningResult:
    """Train a surrogate by alternating limit and exploration selections.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory for an unfitted surrogate.
    measure_function : callable
        Maps ``(n_samples, n_dimensions)`` designs to one or more measure columns. NaN
        raises ``ValueError``. Signed infinity marks a rejected design: the round record
        keeps it, and the model fit or update leaves that row out.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Initial bounded designs, ignored when ``initial_model`` is supplied. An empty
        ``(0, n_dimensions)`` matrix returns model None with ``no-novel-designs``.
    design_space : Box
        Bounds for initial and actively selected designs.
    lower_limits, upper_limits : array_like, optional
        Scalar or per-measure response bounds. An omitted or NaN limit leaves its side
        unrestricted. Without any finite limit, limit rounds request nothing, so a run
        with the default cadences evaluates only the initial designs.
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
        A round for which the cadences schedule no candidate request is skipped with a
        warning; it makes no record.
    initial_model : SurrogateModel, optional
        Fitted model whose retained samples replace ``initial_designs``.
        Retained observations can lie outside the current proposal bounds.
    training_weight_function : callable, optional
        Rule for the observation weights of every fit. None (default) fits and updates
        without weights. The trainer calls
        ``training_weight_function(measures, lower_limits, upper_limits)`` before each fit
        and passes the result to the model's ``fit`` as ``sample_weight``:

        - ``measures`` is a new float64 array of shape ``(n_rows, n_measures)`` with the
          selected measures of the fit rows, in fit order. At the initial fit, the rows are
          the evaluated initial rows in evaluation order. At each update, the rows are the
          model's retained training rows in their stored order, followed by the rows
          evaluated in this round.
        - ``lower_limits`` and ``upper_limits`` are copies of the normalized limit vectors
          of the result, one entry per measure: a missing lower limit is ``-inf``, and a
          missing upper limit is ``+inf``.
        - The function returns one weight per fit row, with shape ``(n_rows,)`` or
          ``(n_rows, 1)``. The trainer sets the weight of a row with an infinite measure
          (a rejected design) to zero, because the fit leaves that row out. The model
          checks the other weights; ``PolynomialSurrogate`` requires finite nonnegative
          weights with at least one positive weight.

        The model's ``fit`` must accept the keyword ``sample_weight``.
        ``PolynomialSurrogate``, ``LinearSurrogate``, and ``SklearnRegressorSurrogate``
        accept it; ``GaussianProcessSurrogate``, ``CascadeForwardSurrogate``, and
        ``NonlinearSurrogate`` do not. The trainer checks a resumed ``initial_model``
        before any work and a new model before the initial evaluation. The check reads
        only the signature of the surrogate's ``fit``. ``SklearnRegressorSurrogate``
        forwards the weights to its estimator, so an estimator whose ``fit`` takes no
        ``sample_weight`` raises inside the initial fit, after the initial evaluation.
        Every weighted update is a complete refit of all rows through ``fit``, so a model
        option that saves work between updates, such as
        ``SklearnRegressorSurrogate.search_interval``, does not apply. A resumed
        ``initial_model`` keeps its fit until the first update, so no weight call happens
        before it. See Notes, "Weighted fits".
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Policy for metrics only, parameters, periodic checkpoints, or full models.
        The default keeps every pre-update model. The cadence counts completed model
        updates, and a round without an update keeps no snapshot.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY)`` keeps no model copy.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of
        each mode.
    rng : numpy.random.Generator | int | None
        Generator controlling stochastic candidate selection.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    allow_repeated_evaluations : bool, default=False
        By default the run excludes already observed designs, including duplicate
        initial rows. Set True to collect repeated observations of noisy functions. The
        run keeps a ledger of the training designs and every evaluated design, also a
        rejected design whose response is infinite. A resumed run starts the ledger
        from the model's retained training rows only, so it can evaluate a design again
        whose earlier response was not retained.
    max_evaluations : int, optional
        Limit on new expensive evaluations, including initialization rows. Resumed
        observations do not count. The run truncates the final batch to the remaining
        budget.
    stop_without_progress : bool, default=False
        True stops the run after a round that requested proposals but found no novel design.
        That round keeps its record, and ``stop_reason`` is ``no-novel-designs``. A round
        without a scheduled request never triggers the stop. The option saves the
        acquisition work of the later rounds, but those rounds draw new starts or pools and
        can use other samplers. An early stop can therefore miss designs that a later round
        would find and leave a less accurate model. The default continues to the iteration
        count or the evaluation budget.
    retain_trace : bool, default=True
        True stores every TopDownIteration in the result. A record holds the selected
        designs and responses. With ``save_candidates=True`` a built-in strategy also
        stores its pool of ``number_candidates`` rows and scores per request, about
        ``8 * number_candidates * (n_dimensions + 1)`` bytes for each request.
    trace_sink : callable, optional
        The run passes each TopDownIteration to this callable as its round ends. Set
        ``retain_trace=False`` to stream records without storing them.
    _record_enricher : callable, optional
        Internal callback that adds performance and physical feasibility measures before
        retention and live streaming. Direct callers normally omit it.

    Returns
    -------
    TopDownActiveLearningResult
        Final model, complete training matrices, and normalized limits. It also holds the
        initial random number generator (RNG) state, effective controls, the completed
        and proposal round counts, stop reason, elapsed wall-clock time, and optionally
        retained records.

    Raises
    ------
    ValueError
        If controls, sampling/prediction batches or evaluated measures are invalid. If a
        measure holds NaN. If a fit or an update batch has no finite row. If
        ``training_weight_function`` does not return one real weight per fit row, or the
        model rejects the weights.
    TypeError
        If ``snapshot_policy`` or ``retain_trace`` has the wrong type. If
        ``training_weight_function`` is neither callable nor None, or the model's ``fit``
        accepts no ``sample_weight``.

    Notes
    -----
    The configured intervals select combined response limits, individual limits, and
    supplemental exploration. Each round combines eligible proposals, evaluates actual
    responses, and updates the current model. By default, only the iteration count and
    the evaluation budget stop the run.

    A new run creates its model with ``model_factory`` after the initial designs pass
    the novelty filter and before their evaluation. It then resolves the limits and fits.
    So a factory error or an unsupported weighted model costs no expensive evaluation.

    Weighted fits. A good or bad label depends only on where the predicted response
    crosses a limit. An ordinary least-squares fit gives every row the same weight. When
    the model cannot follow the response everywhere, rows far from the limits can then
    move the predicted limit crossing away from the true one. Weights that are large near
    a limit make the rows near the limit dominate the fit. This is weighted least
    squares, here a local fit near the limits. The trainer computes the weights again at
    every fit, because each update adds rows. The weights use evaluated measures, not
    predictions, so they do not depend on the current model. For example, with one
    measure, this rule gives the weight ``exp(-1)`` to a row at the distance ``0.3`` (in
    measure units) from its nearest limit. A missing limit gives an infinite distance, so
    the other limit decides. ``np.fmin`` ignores a NaN distance, which ``inf - inf`` gives
    for a rejected design on the side of a missing limit::

        lambda m, lo, up: np.exp(
            -np.sum(np.fmin(np.abs(m - lo), np.abs(m - up)) ** 2, axis=1) / 0.3**2
        )

    NumPy warns about the subtraction ``inf - inf``. Run the rule inside
    ``np.errstate(invalid="ignore")`` to silence the warning; the weight of that row is
    zero in every case.

    Limits: weights cannot repair a model that is too simple near the limits. A narrow
    weight profile leaves fewer effective rows, which can make the fit rank deficient.

    A round without a scheduled request is not a learning round. The run skips it with
    a warning. An update in the last round that requests proposals is the final update
    for snapshots.

    A round that requests proposals but finds no novel design keeps its record, which
    shows what was requested. By default the run continues. The cadences alternate the
    samplers, and each round draws new starts or pools. One empty round therefore does
    not show that later rounds are empty, and stopping there can end learning early.
    ``stop_without_progress=True`` accepts this risk and stops after such a round.
    Such a round does not count in ``completed_rounds``, because it changed neither the
    data nor the model, and its record holds no snapshot. Each record stores NaN as the
    acquisition value of a design whose strategy reported none.

    Rejected designs. A mapping returns signed infinity for a design that it rejects,
    for example after a failed analysis. Such a row gives no regression information,
    but its rejection is an expected result, not malformed data. The round evaluates,
    counts, and records it and adds it to the ledger. The model fit or update leaves it
    out through its complete-row filter, so one rejected design does not end the run. A
    batch without a finite row still raises.

    Progress records. The run writes live records to the logger
    ``designoptpy.surrogate.top_down`` while it works:

    - INFO ``Initial model fitted: new evaluations N; evaluation T s, fitting T s`` after
      the initial evaluation and fit. A resumed ``initial_model`` writes no such record.
    - INFO ``Starting iteration N...`` when a round that requests proposals starts.
    - WARNING ``No candidate request scheduled. Skipping iteration N.`` for a skipped round.
    - WARNING ``No new points to evaluate found in iteration N. Stopping.`` for a
      requesting round without a novel design, or ``Continuing.`` when the run goes on.
    - INFO ``Done with iteration N: new evaluations N; proposal T s, evaluation T s,
      fitting T s`` at the end of each requesting round, also of an empty one.
    - INFO ``Completed N rounds; <stop reason>`` once at the end.

    An empty initial matrix returns before the first record. Each ``T`` is a stage time
    in wall-clock seconds (:func:`time.perf_counter`). The proposal stage covers the
    candidate strategies, the novelty filter, and the budget truncation, but not the
    snapshot copy. The evaluation stage covers the measure call and its output checks,
    and the fitting stage covers the model fit or update. A skipped stage reports 0. The
    library adds no log handler, so the application decides what is displayed.
    ``logging.basicConfig(level=logging.INFO)`` displays the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the
    INFO progress. The records change no result, count, or random draw.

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
    if not isinstance(stop_without_progress, bool):
        raise TypeError("stop_without_progress must be bool")
    if training_weight_function is not None and not callable(training_weight_function):
        raise TypeError("training_weight_function must be callable or None")
    if training_weight_function is not None and initial_model is not None:
        _require_sample_weight_support(initial_model)
    resolved_snapshot_policy = _resolve_snapshot_policy(snapshot_policy)
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    effective = _learning_run_options(
        iterations,
        0,
        max_evaluations=max_evaluations,
        allow_repeated_evaluations=allow_repeated_evaluations,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "snapshot_policy": resolved_snapshot_policy,
            "individual_limit_cadence": individual_limit_cadence,
            "pure_exploration_cadence": pure_exploration_cadence,
            "stop_without_progress": stop_without_progress,
            "training_weight_function": training_weight_function,
        },
    )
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

    # Initialize: evaluate the distinct initial rows and fit, or resume a fitted model.
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        supplied = _real_numeric_array(initial_designs, "initial_designs")
        designs = (
            supplied
            if supplied.shape == (0, design_space.dimension)
            else _validate_box_sample(supplied, design_space, source="initial_designs")
        )
        designs = _eligible_evaluation_rows(
            designs,
            np.empty((0, design_space.dimension), dtype=np.float64),
            allow_repeated_evaluations,
        )
        designs = designs[: _initial_evaluation_count(effective, designs.shape[0])]
        if not designs.shape[0]:
            # An empty initial matrix leaves nothing to fit: no novel design exists.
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
                evaluation_ledger=designs,
                elapsed_seconds=time.perf_counter() - started,
            )
        # Create and check the model before the expensive evaluation, so a factory error
        # or a model without weight support costs no evaluation.
        model = model_factory()
        if training_weight_function is not None:
            _require_sample_weight_support(model)
        evaluation_started = time.perf_counter()
        measures = _evaluate_measure(measure_function, designs)
        lower, upper = _response_limits(lower_limits, upper_limits, measures.shape[1])
        fitting_started = time.perf_counter()
        # The fit leaves out a row whose response is infinite (a rejected design).
        if training_weight_function is None:
            model = model.fit(designs, measures)
        else:
            # _require_sample_weight_support checked that fit accepts this keyword. The
            # SurrogateModel protocol does not declare it, so a mapping passes it.
            weighted: dict[str, object] = {
                "sample_weight": _training_weights(training_weight_function, measures, lower, upper)
            }
            model = model.fit(designs, measures, **weighted)
        evaluated_rows, fits = designs.shape[0], 1
        _LOGGER.info(
            "Initial model fitted: new evaluations %d; evaluation %.3g s, fitting %.3g s",
            evaluated_rows,
            fitting_started - evaluation_started,
            time.perf_counter() - fitting_started,
        )
    else:
        designs, measures = _model_training_data(initial_model)
        if designs.shape[1] != design_space.dimension:
            raise ValueError("initial_model design dimension does not match design_space")
        lower, upper = _response_limits(lower_limits, upper_limits, measures.shape[1])
        # A resumed model keeps its fit until the first update.
        model = initial_model
    # In-run ledger: the training rows and every evaluated row.
    known = _stable_unique_rows(designs)
    initial_design_data = designs
    # The result training data are the rows that the model fitted, so a rejected design
    # stays in the ledger and in the records but not in the training data.
    designs, measures = _model_training_data(model, "model")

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
    # earlier, so its update keeps the final snapshot. Search downward: the scan stops at
    # the first match, usually the last iteration.
    last_requesting_round = next(
        (number for number in range(iterations, 0, -1) if requests_proposals(number)), 0
    )

    history = _RoundHistory[TopDownIteration](
        retain_trace, trace_sink, resolved_snapshot_policy.retain_final
    )
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    # Rounds that call a strategy, counted also without a retained trace.
    proposal_rounds = 0
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        # A round without a scheduled request is skipped with a warning:
        # no strategy was asked for a design, so the round makes no record.
        if not requests_proposals(iteration):
            _LOGGER.warning("No candidate request scheduled. Skipping iteration %d.", iteration)
            continue
        _LOGGER.info("Starting iteration %d...", iteration)
        proposal_started = time.perf_counter()
        proposal_rounds += 1
        # Every request of this round shares the model and the ledger.
        request = functools.partial(
            CandidateRequest,
            model=AcquisitionModel(model),
            design_space=design_space,
            iteration=iteration,
            rng=generator,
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
        proposal_seconds = time.perf_counter() - proposal_started
        is_final = (
            _is_final_round(
                effective,
                iteration,
                evaluated_rows,
                proposed.shape[0],
                stop_without_progress=stop_without_progress,
            )
            or iteration == last_requesting_round
        )
        parameters_before: object | None = None
        model_before: SurrogateModel | None = None
        evaluation_seconds = fitting_seconds = 0.0
        if proposed.shape[0]:
            # Only an update keeps a snapshot: the cadence counts completed updates.
            # With retain_final, the history also holds the state of an update that the
            # cadence skips, in case empty rounds end the run.
            parameters_before, model_before = history.snapshot_before_update(
                resolved_snapshot_policy, model, iterations, actual_final=is_final
            )
            # A row with an infinite response stays in the record; the update leaves it
            # out of the fit and raises only when no new row is finite.
            evaluation_started = time.perf_counter()
            selected_measures = _evaluate_measure(measure_function, proposed, measures.shape[1])
            evaluation_seconds = time.perf_counter() - evaluation_started
            known = _stable_unique_rows(np.vstack((known, proposed)))
            fitting_started = time.perf_counter()
            if training_weight_function is None:
                model = model.update(proposed, selected_measures)
            else:
                # A weighted update refits the retained rows followed by the new rows, so
                # every weight follows the fit order. As in update, the new batch needs a
                # finite row.
                _training_matrices(proposed, selected_measures)
                fit_designs = np.vstack((designs, proposed))
                fit_measures = np.vstack((measures, selected_measures))
                weighted = {
                    "sample_weight": _training_weights(
                        training_weight_function, fit_measures, lower, upper
                    )
                }
                model = model.fit(fit_designs, fit_measures, **weighted)
            fitting_seconds = time.perf_counter() - fitting_started
            designs, measures = _model_training_data(model, "model")
            evaluated_rows += proposed.shape[0]
            fits += 1
        else:
            # Keep the record. By default the run continues, because a later round can use
            # another sampler; stop_without_progress stops after this record instead.
            _LOGGER.warning(
                "No new points to evaluate found in iteration %d. %s.",
                iteration,
                "Stopping" if stop_without_progress else "Continuing",
            )
            selected_measures = np.empty((0, measures.shape[1]), dtype=float)
        record = TopDownIteration(
            iteration,
            CandidateMode.EXPLORATION if do_exploration else CandidateMode.LIMIT,
            proposed,
            selected_measures,
            acquisition,
            tuple(selections),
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
        _LOGGER.info(
            "Done with iteration %d: new evaluations %d; proposal %.3g s, evaluation %.3g s, "
            "fitting %.3g s",
            iteration,
            proposed.shape[0],
            proposal_seconds,
            evaluation_seconds,
            fitting_seconds,
        )
        if stop_without_progress and not proposed.shape[0]:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break
    _LOGGER.info("Completed %d rounds; %s", history.completed_rounds, stop_reason.value)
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
        proposal_rounds=proposal_rounds,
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
        Regional sampler with the call interface of :class:`RegionalSamplingFunction`,
        plus the options that the strategy binds.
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
    lower_limits: ArrayLike | None = None,
    upper_limits: ArrayLike | None = None,
    *,
    model_type: TopDownModelType = "gaussian",
    point_candidate_count: int | None = None,
    initial_model: SurrogateModel | None = None,
    model_factory: ConfigurableModelFactory | None = None,
    model_options: Mapping[str, object] | None = None,
    training_weight_function: TrainingWeightFunction | None = None,
    new_model_initial_region: Box | FloatArray | None = None,
    new_model_initial_region_growth: float = 0.1,
    iterations: int = 30,
    number_initial_evaluations: int = 10,
    measure_choice: str | int = "performance",
    individual_limit_cadence: int | float | None = 3,
    pure_exploration_cadence: int | float | None = np.inf,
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
    rng: np.random.Generator | int | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
    stop_without_progress: bool = False,
    retain_trace: bool = True,
    trace_sink: Callable[[TopDownIteration], None] | None = None,
) -> TopDownActiveLearningResult:
    """Train top-down directly from a bottom-up mapping and design bounds.

    This function is the high-level top-down active-learning workflow. The lower-level
    :func:`train_top_down` remains available for callers that already have a scalar
    measure callback, initial designs, and candidate strategies.

    Option bundles are mappings. Common sampling
    options are merged with route-specific options, with route-specific values taking
    precedence. Implementation-specific model and sampler keyword arguments therefore
    remain available without weakening type and shape validation.

    Parameters
    ----------
    bottom_up_mapping : callable
        Maps sample-major (one row per sample) designs to performance and physical
        feasibility data. NaN raises ``ValueError``. Signed infinity in the selected
        group marks a rejected design: it stays in the records and the ledger, and the
        model fit or update leaves that row out. The other group can hold signed
        infinite requirement signals; it does not enter the model and stays unchanged in
        the records.
    design_space_lower, design_space_upper : ndarray of shape (n_dimensions,)
        Finite design bounds.
    lower_limits, upper_limits : array_like, optional
        Limits for the selected measure columns. An omitted or NaN limit leaves its side
        unrestricted. Without any finite limit and with the default cadences, every round
        schedules no request, so the run evaluates only the initial designs. Pass
        ``upper_limits=0`` to learn the zero boundary.
    point_candidate_count : int or None, default=None
        Candidate count per route of the random samplers ``sample_limit_random`` and
        ``sample_exploration_random``, the point-prediction defaults. None uses
        :func:`~designoptpy.surrogate.sampling.default_candidate_count`, which gives
        ``min(1_000_000, floor(53_687_091 / (3 * n_dimensions + 8)))``. That default is a
        thorough search. It resolves the predicted boundary finely. Each route predicts
        up to one million candidates and stores about
        ``8 * count * (4 * n_dimensions + 8)`` bytes while it ranks its pool, up to about
        546 MiB. Pass a smaller count for a cheaper, coarser search. An
        ``acquisition_parameters`` entry in the route options takes precedence.
    model_type : {"gaussian", "point-prediction"}, default="gaussian"
        The default model and regional samplers follow this choice.
        Gaussian uses ``GaussianProcessSurrogate`` and optimized acquisition samplers.
        Point prediction uses ``CascadeForwardSurrogate`` and random maximin samplers.
        See Notes for the named routes and their settings.
        The name follows the choice-name rule of :mod:`designoptpy.core.choices`, so
        ``"Point_Prediction"`` names ``"point-prediction"``; short forms are not accepted.
    initial_model : SurrogateModel, optional
        Existing fitted model; suppresses initial bottom-up sampling.
    model_factory : ConfigurableModelFactory, optional
        Configured surrogate factory overriding the family selected by
        ``model_type``.
    model_options : mapping, optional
        Keyword arguments forwarded to the selected model factory.
    training_weight_function : callable, optional
        Rule for the observation weights of every fit, called as
        ``training_weight_function(measures, lower_limits, upper_limits)`` with the
        selected measures of the fit rows in fit order and the normalized limits. None
        (default) fits without weights. :func:`train_top_down` states the row order, the
        zero weight of rejected designs, and the refit of all rows at every update.
        The model's ``fit`` must accept ``sample_weight``. The default models of both
        ``model_type`` values do not, so pass a ``model_factory`` such as
        ``PolynomialSurrogate`` or ``LinearSurrogate``. An unsupported model raises
        ``TypeError`` after the initial sampling and before the initial evaluation; a
        resumed ``initial_model`` is checked before any work and keeps its fit until the
        first update.
    new_model_initial_region : Box or ndarray, optional
        Initial-sampling box or ``(2, n_dimensions)`` lower/upper matrix.
    new_model_initial_region_growth : float
        Nonnegative fractional growth of the initial region within design bounds.
    iterations, number_initial_evaluations : int
        Active-learning iteration count and positive initial sample count.
    measure_choice : {"performance", "solution", "physical-feasibility"} or int
        Selected measures: ``"performance"``, ``"solution"``, or 1 selects performance
        measures; ``"physical-feasibility"`` or 2 selects physical feasibility measures.
        Names ignore case, hyphens, and underscores. The result stores the canonical form.
    individual_limit_cadence : int or float, optional
        Positive iteration interval for cycling individual finite limits;
        infinity retains combined-limit rounds; ``None`` disables all limit sampling.
    pure_exploration_cadence : int or float, optional
        Positive iteration interval for supplemental exploration; infinity or ``None``
        disables that route. A round that neither cadence schedules is skipped with a
        warning and without a record, as in :func:`train_top_down`.
    sampling_common_options : mapping, optional
        Base options merged into both regional sampling calls. The merged options must
        not repeat a keyword that the workflow passes: ``rng``, ``evaluation_ledger``,
        or ``allow_repeated_evaluations``. A repeated keyword raises ``TypeError``.
        Each sampler owns its settings. Bind a setting of one sampler in its route
        options. For example,
        ``sampling_limits_options={"acquisition_parameters": {"ExplorationFactor": 0.8}}``
        sets the factor of ``sample_limit_optimal_acquisition``, and
        ``sampling_limits_options={"acquisition_parameters": 5000}`` sets the pool size
        of ``sample_limit_random``.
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
        The default keeps every pre-update model.
        The cadence counts completed model updates, as in :func:`train_top_down`.
        ``ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY)`` keeps no model copy.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of
        each mode.
    rng : numpy.random.Generator | int | None
        Generator controlling every stochastic stage.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    allow_repeated_evaluations : bool, default=False
        By default the run excludes already observed designs, including duplicate
        initial rows. Set True to collect repeated observations of noisy functions. The
        ledger rule of :func:`train_top_down` applies.
    max_evaluations : int, optional
        Limit on new expensive evaluations, including initialization rows. Resumed
        observations do not count. The run truncates the final batch to the remaining
        budget.
    stop_without_progress : bool, default=False
        True stops after a round that requested proposals but found no novel design, with
        ``stop_reason`` ``no-novel-designs``. The stop rule and its accuracy risk of
        :func:`train_top_down` apply.
    retain_trace : bool, default=True
        True stores every TopDownIteration with its performance measures, physical
        feasibility measures, and response metadata. :func:`train_top_down` states the
        trace size.
    trace_sink : callable, optional
        Receives TopDownIteration records with performance measures, physical feasibility
        measures, and response metadata, including when retain_trace=False.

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
        If ``model_type`` is a string other than ``"gaussian"`` or ``"point-prediction"``.
        If ``training_weight_function`` does not return one real weight per fit row, or
        the model rejects the weights.
    TypeError
        If merged sampling options repeat a workflow keyword, or a control has the wrong
        type. If ``model_type`` is not a string. If ``training_weight_function`` is neither
        callable nor None, or the model's ``fit`` accepts no ``sample_weight``.

    Notes
    -----
    The function selects the requested bottom-up measures and configures its regional
    candidate routes. It merges common sampling options before route-specific
    overrides. It resumes from retained observations when an initial model is supplied.

    With ``model_type="gaussian"``, the function constructs ``GaussianProcessSurrogate``.
    It uses ``sample_limit_optimal_acquisition`` for limit sampling and
    ``sample_exploration_optimal_acquisition`` for regional exploration.
    Both routes use local acquisition optimization from sampled trial starts.
    The limit sampler's default exploration factor is 0.5. Its score is
    ``0.5*sigma - d``.
    Here sigma is the predictive standard deviation, and d is the distance from the
    predicted mean to the nearer finite response boundary.
    This factor balances uncertainty against boundary proximity. The score is a margin,
    not a probability.
    Regional exploration maximizes predictive uncertainty subject to its predicted-region
    constraint.

    With ``model_type="point-prediction"``, the function constructs the nonlinear
    cascade-forward neural network ``CascadeForwardSurrogate``.
    It uses ``sample_limit_random`` for limit sampling and ``sample_exploration_random``
    for regional exploration.
    Both routes rank sampled candidates by distance from their nearest retained training
    design.
    Limit sampling first applies a boundary-proximity cutoff. Exploration first prefers
    the requested response region.
    If no exploration candidate belongs, it chooses the nearest predicted region
    instead.
    Their pool size is ``point_candidate_count``, or the default count of
    :func:`~designoptpy.surrogate.sampling.default_candidate_count` when it is None.

    Each regional sampler returns its selection evidence, and each round record keeps it
    in ``candidate_selections``. Exploration records region membership and fallback. The
    optimized routes record the acquisition value and optimizer result. The random routes
    rank by distance and compute no acquisition value, so their rows store NaN in
    ``TopDownIteration.acquisition``.

    A supplied ``model_factory`` overrides model construction; ``initial_model`` resumes an existing
    fitted model.
    Supplied regional samplers or candidate strategies override their corresponding default routes.
    ``model_type`` still selects the remaining default routes.
    Choose overrides that support those remaining model and sampler contracts.

    Progress records. The run writes the INFO record ``Performing initial sampling...``
    to the logger ``designoptpy.surrogate.top_down`` before it draws the initial designs.
    A resumed ``initial_model`` writes no such record. :func:`train_top_down` then writes
    the initial-fit, round, and completion records to the same logger, and its Notes
    list them with their severities and stage times. The library adds no log handler.
    ``logging.basicConfig(level=logging.INFO)`` displays the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the
    INFO progress. The records change no result, count, or random draw.

    A mapping stores option names as keys and their settings as values. A factory
    creates a new model.
    Cadence is the interval between the indicated kinds of training rounds. Acquisition
    scores rank proposed designs.
    A point-prediction model supplies means without uncertainty; a Gaussian process also
    models response variation.
    A snapshot is an independent saved state copy; checkpoints retain such copies at
    selected rounds.
    The trace stores completed rounds with performance measures, physical feasibility measures,
    and response metadata.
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
    if point_candidate_count is not None and (
        isinstance(point_candidate_count, bool)
        or not isinstance(point_candidate_count, int)
        or point_candidate_count < 1
    ):
        raise ValueError("point_candidate_count must be a positive integer or None")
    # The initial designs are drawn before train_top_down runs, so check the callable here.
    if training_weight_function is not None and not callable(training_weight_function):
        raise TypeError("training_weight_function must be callable or None")
    # DesignOptRs matches the model type under the same choice-name rule.
    model_type = parse_choice(model_type, ("gaussian", "point-prediction"), name="model_type")
    default_limit: ConfigurableRegionalSamplingFunction
    default_exploration: ConfigurableRegionalSamplingFunction
    if model_type == "gaussian":
        default_factory: ConfigurableModelFactory = GaussianProcessSurrogate
        default_limit = sample_limit_optimal_acquisition
        default_exploration = sample_exploration_optimal_acquisition
    else:
        default_factory = CascadeForwardSurrogate
        default_limit = sample_limit_random
        default_exploration = sample_exploration_random
    limit_function = default_limit if sampling_limits_function is None else sampling_limits_function
    exploration_function = (
        default_exploration
        if sampling_exploration_function is None
        else sampling_exploration_function
    )

    # The random samplers own their pool size. Bind point_candidate_count to them below the
    # caller's common and route options, so the caller's options take precedence.
    common_options = {} if sampling_common_options is None else dict(sampling_common_options)
    limit_options = dict(sampling_limits_options or {})
    exploration_options = dict(sampling_exploration_options or {})
    point_options: dict[str, object] = (
        {} if point_candidate_count is None else {"acquisition_parameters": point_candidate_count}
    )
    limit_common = {
        **(point_options if limit_function is sample_limit_random else {}),
        **common_options,
    }
    exploration_common = {
        **(point_options if exploration_function is sample_exploration_random else {}),
        **common_options,
    }
    random_limit = (
        limit_strategy is None
        and individual_limit_cadence is not None
        and limit_function is sample_limit_random
    )
    random_exploration = (
        exploration_strategy is None
        and pure_exploration_cadence is not None
        and np.isfinite(pure_exploration_cadence)
        and exploration_function is sample_exploration_random
    )
    # Reject an invalid random-route candidate count before physical initialization.
    route_counts = [
        _candidate_count({**common, **route}.get("acquisition_parameters"), design_space.dimension)
        for active, common, route in (
            (random_limit, limit_common, limit_options),
            (random_exploration, exploration_common, exploration_options),
        )
        if active
    ]
    effective_candidate_count = route_counts[0] if route_counts else 0

    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    options = {} if model_options is None else dict(model_options)
    configured_factory = functools.partial(
        default_factory if model_factory is None else model_factory, **options
    )

    initial_evaluation_data: BottomUpEvaluation | None = None
    latest_evaluation: BottomUpEvaluation | None = None
    use_performance = _use_performance(measure_choice)

    def evaluate(designs: FloatArray) -> FloatArray:
        """Evaluate and record the selected bottom-up measures.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Designs passed to the bottom-up mapping.

        Returns
        -------
        ndarray of shape (n_samples, n_measures)
            Selected performance or physical feasibility measures. Signed infinity
            marks a rejected design.

        Raises
        ------
        ValueError
            If the selected group is unavailable, or any group holds NaN.

        Notes
        -----
        Only the selected group enters the model. :func:`train_top_down` passes a row
        with an infinite selected value to the model, whose complete-row filter leaves
        it out of the fit. Signed infinity in the other group is a requirement signal and
        stays in the records.
        """
        nonlocal initial_evaluation_data, latest_evaluation
        evaluation = _evaluate_bottom_up(bottom_up_mapping, designs, allow_infinite=True)
        latest_evaluation = evaluation
        if initial_model is None and initial_evaluation_data is None:
            initial_evaluation_data = evaluation
        return _chosen_measure(evaluation, use_performance)

    def enrich_record(record: TopDownIteration) -> TopDownIteration:
        """Attach performance and physical feasibility measures before saving the record.

        Parameters
        ----------
        record : TopDownIteration
            Newly completed low-level selection/evaluation evidence.

        Returns
        -------
        TopDownIteration
            Complete response evidence for the selected rows. Empty rounds keep
            unavailable measures. Only the latest evaluation is needed, so this
            enrichment does not accumulate a separate evaluation history.
        """
        if record.selected_designs.shape[0] and latest_evaluation is not None:
            record = replace(
                record,
                performance=latest_evaluation.performance,
                physical_feasibility=latest_evaluation.physical_feasibility,
                response_metadata=latest_evaluation.metadata,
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
        _LOGGER.info("Performing initial sampling...")
        initial_designs = _initial_sample(
            initial_sampling_function,
            region,
            number_initial_evaluations,
            generator,
            initial_options,
            allow_repeated_evaluations,
        )
    else:
        initial_designs = np.empty((0, design_space.dimension), dtype=np.float64)

    if limit_strategy is None:
        limit_selector: CandidateStrategy = _configured_regional_strategy(
            limit_function, limit_common, limit_options
        )
    else:
        limit_selector = limit_strategy
    if exploration_strategy is None:
        exploration_selector: CandidateStrategy = _configured_regional_strategy(
            exploration_function, exploration_common, exploration_options
        )
    else:
        exploration_selector = exploration_strategy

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
        stop_without_progress=stop_without_progress,
        retain_trace=retain_trace,
        trace_sink=trace_sink,
        _record_enricher=enrich_record,
        pure_exploration_cadence=pure_exploration_cadence,
        initial_model=initial_model,
        training_weight_function=training_weight_function,
        snapshot_policy=snapshot_policy,
        rng=generator,
    )

    initial_evaluation = initial_evaluation_data if initial_model is None else None
    assert result.effective_options is not None
    effective = replace(
        result.effective_options,
        candidate_count=effective_candidate_count,
        initial_rng_state=initial_rng_state,
        route_options={
            **dict(result.effective_options.route_options or {}),
            "model_type": model_type,
            "point_candidate_count": (
                default_candidate_count(design_space.dimension)
                if point_candidate_count is None
                else point_candidate_count
            ),
            "model_options": options,
            "sampling_common_options": common_options,
            "sampling_limits_options": limit_options,
            "sampling_exploration_options": exploration_options,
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
        initial_response_metadata=(
            None if initial_evaluation is None else initial_evaluation.metadata
        ),
        measure_choice=_canonical_measure_choice(measure_choice),
        model_type=model_type,
        # Time the whole facade call: initial sampling runs before train_top_down starts.
        elapsed_seconds=time.perf_counter() - started,
    )
