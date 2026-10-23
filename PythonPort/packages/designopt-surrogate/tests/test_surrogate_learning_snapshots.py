"""Test active-learning snapshot retention and final checkpoints in every trainer.

A snapshot is an independent saved copy of model state or of selected model parameters,
taken before a round updates the model. The snapshot mode and cadence select the rounds
that keep one, and the final round can keep one as the final checkpoint.
The controlled models change in place during updates, so a saved design matrix that
keeps its earlier rows proves an independent copy.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import BoolArray, FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    ActiveLearningSnapshotPolicy,
    BayesianUncertaintyResult,
    CandidateRequest,
    CandidateSelection,
    ClassificationPredicate,
    ClassificationPrediction,
    Prediction,
    SnapshotMode,
    SvmActiveLearningResult,
    TopDownActiveLearningResult,
    train_bayesian_uncertainty,
    train_svm_active,
    train_top_down,
)
from designopt.surrogate.active_learning import BayesianUncertaintyIteration
from designopt.surrogate.classification import SvmActiveLearningIteration
from designopt.surrogate.top_down import TopDownIteration

UNIT_BOX = Box([0.0], [1.0])
# Labels of the controlled resumed classifiers: feasible when the response is <= 0.5.
AT_MOST_HALF = ClassificationPredicate("performance", -np.inf, 0.5)
Record = TopDownIteration | BayesianUncertaintyIteration | SvmActiveLearningIteration
Result = TopDownActiveLearningResult | BayesianUncertaintyResult | SvmActiveLearningResult


class ResponseModel:
    """Retain observations and predict y = x in every output with unit uncertainty.

    Update changes this model in place, so only an independent copy keeps earlier state.
    """

    def __init__(self) -> None:
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Own the fitted observations so later updates can change model state."""
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Append newly evaluated rows and refit the retained state."""
        if self.design_samples is None or self.measures is None:
            raise RuntimeError("fit required")
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the analytic mean x in every fitted output column with unit uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.repeat(np.asarray(designs, dtype=float)[:, :1], columns, axis=1)
        return Prediction(mean, np.ones_like(mean))


class NoCopyResponseModel(ResponseModel):
    """Represent a valid predictor that cannot provide full-state snapshots."""

    def __deepcopy__(self, _: object) -> NoCopyResponseModel:
        """Reject state copies so modes without snapshots must remain usable."""
        raise TypeError("model state cannot be copied")


@dataclass
class BoundaryClassifier:
    """Retain labels and predict the analytic decision score x - 0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return finite decision scores and their predicted binary labels."""
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


class NoCopyBoundaryClassifier(BoundaryClassifier):
    """Represent a valid classifier whose complete state cannot be copied."""

    def __deepcopy__(self, _: object) -> NoCopyBoundaryClassifier:
        """Reject full-state copying outside modes that explicitly request it."""
        raise TypeError("classifier state cannot be copied")


def fit_boundary_classifier(
    designs: FloatArray, labels: BoolArray, two_options: object, one_options: object
) -> BoundaryClassifier:
    """Retain the supplied observations as the controlled classifier."""
    return BoundaryClassifier(designs.copy(), labels.copy())


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the controlled analytic response y = x for every proposed row."""
    return designs[:, :1]


def forbidden(*args: object, **kwargs: object) -> object:
    """Fail if physical evaluation runs after a required boundary rejection."""
    raise AssertionError("unexpected physical evaluation")


def paired_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return a two-point pool whose first row is the observed design 0.25."""
    return np.resize(np.array([[0.25], [0.75]]), (count, 1))


def keep_starts(
    acquisition: Callable[[FloatArray], FloatArray],
    box: Box,
    starts: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the sampled starts so that ranking alone selects the designs."""
    return starts.copy()


def design_snapshotter(model: ResponseModel) -> FloatArray | None:
    """Save the training designs as the model parameters."""
    return None if model.design_samples is None else model.design_samples.copy()


def snapshot_policy(
    mode: SnapshotMode, *, retain_final: bool = True, cadence: int = 3
) -> ActiveLearningSnapshotPolicy:
    """Return a policy that saves training designs as parameters in parameter mode."""
    return ActiveLearningSnapshotPolicy(
        mode,
        cadence=cadence,
        retain_final=retain_final,
        parameter_snapshotter=design_snapshotter if mode is SnapshotMode.PARAMETERS else None,
    )


def snapshot_designs(record: Record, mode: SnapshotMode) -> FloatArray | None:
    """Return the pre-update training designs that the snapshot mode saved, or None.

    Parameter mode saves the designs as parameters. Checkpoint mode saves a model copy.
    """
    if mode is SnapshotMode.PARAMETERS:
        saved = record.model_parameters_before_update
        return None if saved is None else np.asarray(saved)
    model = record.model_before_update
    return None if model is None else np.asarray(model.design_samples)


ROUND_DESIGNS = (np.array([[0.3], [0.2]]), np.array([[0.6], [0.7]]))


def uneven_budget_run(
    route: str,
    policy: ActiveLearningSnapshotPolicy,
    events: list[Record],
    *,
    retain_trace: bool = True,
    copyable: bool = True,
) -> Result:
    """Run two-design rounds under a budget of three new evaluations.

    Every route resumes from one observation at x = 0 and proposes the same two novel
    designs in each round. Top-down uses one controlled strategy call per round.
    Bayesian learning proposes one design for each of two outputs. The classifier
    selects two designs per round. The learning decisions stay inside each real trainer.
    """
    rounds = iter(ROUND_DESIGNS)
    initial = np.array([[0.0]])
    if route == "top_down":
        model_type = ResponseModel if copyable else NoCopyResponseModel

        def strategy(request: CandidateRequest) -> CandidateSelection:
            """Propose the next controlled pair of novel designs."""
            designs = next(rounds)
            return CandidateSelection(designs, np.ones(designs.shape[0]))

        return train_top_down(
            model_type,
            response,
            np.empty((0, 1)),
            Box([0], [1]),
            upper_limits=1,
            initial_model=model_type().fit(initial, np.array([[0.0]])),
            iterations=4,
            individual_limit_cadence=np.inf,
            limit_strategy=strategy,
            max_evaluations=3,
            snapshot_policy=policy,
            retain_trace=retain_trace,
            trace_sink=events.append,
        )
    if route == "bayesian":
        model_type = ResponseModel if copyable else NoCopyResponseModel
        choices = iter(np.vstack(ROUND_DESIGNS))
        return train_bayesian_uncertainty(
            lambda designs: np.hstack((designs[:, :1], designs[:, :1])),
            Box([0], [1]),
            initial_model=model_type().fit(initial, np.array([[0.0, 0.0]])),
            iterations=4,
            batch_size=1,
            sampling_function=lambda *_: np.array([[0.5]]),
            optimizer=lambda acquisition, *_: next(choices)[None, :],
            max_evaluations=3,
            snapshot_policy=policy,
            retain_trace=retain_trace,
            trace_sink=events.append,
            logging_level=None,
        )
    classifier_type = BoundaryClassifier if copyable else NoCopyBoundaryClassifier
    return train_svm_active(
        response,
        Box([0], [1]),
        None,
        0.5,
        initial_model=classifier_type(initial.copy(), np.array([True])),
        resume_predicate=AT_MOST_HALF,
        classifier_trainer=lambda designs, labels, *_: classifier_type(
            designs.copy(), labels.copy()
        ),
        iterations=4,
        candidate_count=2,
        number_new_samples_per_iteration=2,
        sampling_function=lambda *_: next(rounds),
        max_evaluations=3,
        snapshot_policy=policy,
        retain_trace=retain_trace,
        trace_sink=events.append,
        logging_level=None,
    )


def test_snapshot_policy_retention_follows_cadence_and_the_final_round() -> None:
    """Parameter, checkpoint, and full-model policies retain the documented rounds.

    With cadence 2 over five rounds, parameters and checkpoints keep rounds 2 and 4,
    plus the final round 5 unless retain_final is false.
    A round before its update holds one initial row plus one row per earlier round.
    """
    with pytest.raises(ValueError, match="parameter_snapshotter"):
        ActiveLearningSnapshotPolicy(SnapshotMode.PARAMETERS)
    with pytest.raises(ValueError, match="cadence"):
        ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=0)
    no_final = ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=2, retain_final=False)
    assert [index for index in range(1, 6) if no_final.retains_iteration(index, 5)] == [2, 4]

    def run(**options: object) -> TopDownActiveLearningResult:
        return train_top_down(
            ResponseModel,
            lambda designs: designs.copy(),
            np.array([[0.0]]),
            UNIT_BOX,
            lower_limits=0.0,
            upper_limits=1.0,
            iterations=5,
            limit_strategy=lambda request: CandidateSelection(
                np.array([[request.iteration / 10.0]]), np.array([1.0])
            ),
            individual_limit_cadence=1,
            **options,  # type: ignore[arg-type]
        )

    parameters = run(
        snapshot_policy=ActiveLearningSnapshotPolicy(
            SnapshotMode.PARAMETERS,
            cadence=2,
            parameter_snapshotter=lambda model: {"training_rows": model.design_samples.shape[0]},
        )
    )
    assert all(record.model_before_update is None for record in parameters.iterations)
    assert [
        None
        if record.model_parameters_before_update is None
        else record.model_parameters_before_update["training_rows"]
        for record in parameters.iterations
    ] == [None, 2, None, 4, 5]
    checkpoints = run(
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=2)
    )
    assert [
        None
        if record.model_before_update is None
        else record.model_before_update.design_samples.shape[0]
        for record in checkpoints.iterations
    ] == [None, 2, None, 4, 5]
    assert checkpoints.snapshot_policy.mode is SnapshotMode.CHECKPOINTS
    full = run(snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS))
    assert all(record.model_before_update is not None for record in full.iterations)
    assert full.snapshot_policy.mode is SnapshotMode.FULL_MODELS


def test_default_snapshot_policy_keeps_every_preupdate_model() -> None:
    """The default policy (cadence 1) keeps an independent pre-update model.

    The live model changes in place, so the saved designs 0 and 1 prove a copy.
    """
    result = train_bayesian_uncertainty(
        response,
        UNIT_BOX,
        iterations=1,
        initial_model=ResponseModel().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
        batch_size=2,
        sampling_function=lambda box, count, rng: np.linspace(0.25, 0.75, count)[:, None],
        optimizer=keep_starts,
        logging_level="off",
    )
    snapshot = result.iterations[0].model_before_update
    assert snapshot is not None
    assert snapshot is not result.model
    assert_allclose(snapshot.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert result.options.snapshot_policy.mode is SnapshotMode.FULL_MODELS


def test_bayesian_snapshot_cadence_retains_checkpoints_and_final_iteration() -> None:
    """Checkpoints with cadence 2 over three rounds keep round 2 and the final round 3."""
    result = train_bayesian_uncertainty(
        response,
        UNIT_BOX,
        iterations=3,
        initial_model=ResponseModel().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
        batch_size=2,
        allow_repeated_evaluations=True,
        sampling_function=lambda box, count, rng: np.linspace(0.0, 1.0, count)[:, None],
        optimizer=keep_starts,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=2),
        logging_level="off",
    )
    assert [record.model_before_update is not None for record in result.iterations] == [
        False,
        True,
        True,
    ]
    assert all(record.model_parameters_before_update is None for record in result.iterations)
    assert result.options.snapshot_policy.mode is SnapshotMode.CHECKPOINTS


@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
@pytest.mark.parametrize("retain_final", [False, True])
def test_off_cadence_budget_stop_retains_actual_preupdate_state(
    mode: SnapshotMode, retain_final: bool
) -> None:
    """Snapshot retention follows the completed budget-limited final round.

    The model update changes the live model, so the saved design 0.25 proves a copy.
    """
    result = train_bayesian_uncertainty(
        lambda x: x,
        UNIT_BOX,
        initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
        iterations=4,
        batch_size=2,
        sampling_function=paired_sampler,
        optimizer=keep_starts,
        max_evaluations=1,
        snapshot_policy=snapshot_policy(mode, retain_final=retain_final),
        logging_level="off",
    )
    assert result.stop_reason == "evaluation_budget"
    saved = snapshot_designs(result.iterations[-1], mode)
    if retain_final:
        assert_allclose(saved, [[0.25]], atol=1e-12)
    else:
        assert saved is None


@pytest.mark.parametrize("route", ["bayesian", "top_down"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_actual_final_snapshot_covers_empty_final_rounds(route: str, mode: SnapshotMode) -> None:
    """Both regression trainers preserve the actual final pre-update data.

    Every proposal is the known design 0.25. The Bayesian trainer stops at its first
    empty round. The top-down trainer continues through its four rounds, and the last
    one is final.
    """
    model = ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]]))
    if route == "bayesian":
        result = train_bayesian_uncertainty(
            lambda x: x,
            UNIT_BOX,
            initial_model=model,
            iterations=4,
            batch_size=2,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.25),
            optimizer=keep_starts,
            snapshot_policy=snapshot_policy(mode),
            logging_level="off",
        )
        expected_stop, expected_rounds = "no_novel_designs", 1
    else:
        result = train_top_down(
            ResponseModel,
            lambda x: x,
            np.empty((0, 1)),
            UNIT_BOX,
            initial_model=model,
            upper_limits=0.5,
            iterations=4,
            individual_limit_cadence=np.inf,
            limit_strategy=lambda request: CandidateSelection([[0.25]], [1.0]),
            snapshot_policy=snapshot_policy(mode),
            logging_level=None,
        )
        expected_stop, expected_rounds = "iterations_completed", 4
    assert result.stop_reason == expected_stop
    assert len(result.iterations) == expected_rounds
    assert_allclose(snapshot_designs(result.iterations[-1], mode), [[0.25]], atol=1e-12)


@pytest.mark.parametrize("stop", ["evaluation_budget", "no_novel_designs"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_classifier_sparse_final_snapshot_follows_actual_stop(
    stop: str, mode: SnapshotMode
) -> None:
    """Sparse classifier snapshots retain the actual final pre-update data."""
    result = train_svm_active(
        lambda x: x,
        UNIT_BOX,
        None,
        0.5,
        initial_model=BoundaryClassifier(np.array([[0.25]]), np.array([True])),
        resume_predicate=AT_MOST_HALF,
        classifier_trainer=fit_boundary_classifier,
        iterations=4,
        candidate_count=2,
        sampling_function=(lambda box, count, rng: np.full((count, 1), 0.25))
        if stop == "no_novel_designs"
        else paired_sampler,
        max_evaluations=1 if stop == "evaluation_budget" else None,
        snapshot_policy=snapshot_policy(mode),
        logging_level="off",
    )
    assert result.stop_reason == stop
    assert_allclose(snapshot_designs(result.iterations[-1], mode), [[0.25]], atol=1e-12)


def test_top_down_empty_final_round_keeps_its_checkpoint() -> None:
    """An empty last iteration retains final state, and the run completes its iterations.

    The limit strategy is asked for a design and returns none, so the round is empty.
    """
    result = train_top_down(
        ResponseModel,
        forbidden,
        np.empty((0, 1)),
        UNIT_BOX,
        initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
        upper_limits=0.5,
        iterations=1,
        individual_limit_cadence=np.inf,
        limit_strategy=lambda request: CandidateSelection(np.empty((0, 1))),
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=3),
    )
    assert result.stop_reason == "iterations_completed"
    assert_allclose(result.iterations[-1].model_before_update.design_samples, [[0.25]], atol=1e-12)


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize(
    "mode", [SnapshotMode.METRICS_ONLY, SnapshotMode.CHECKPOINTS, SnapshotMode.PARAMETERS]
)
def test_modes_without_final_retention_accept_noncopyable_models(
    route: str, mode: SnapshotMode
) -> None:
    """Metrics and off-cadence retain_final=False modes copy no model state, also when final."""

    def reject_snapshot(_: object) -> object:
        """Reject an unnecessary parameter snapshot outside its requested cadence."""
        pytest.fail("off-cadence parameter snapshot was requested")

    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=10,
        retain_final=False,
        parameter_snapshotter=reject_snapshot if mode is SnapshotMode.PARAMETERS else None,
    )
    events: list[Record] = []
    result = uneven_budget_run(route, policy, events, retain_trace=False, copyable=False)
    assert result.stop_reason == "evaluation_budget"
    assert result.final_checkpoint is None
    assert [event.iteration for event in events] == [1, 2]
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.CHECKPOINTS, SnapshotMode.PARAMETERS])
@pytest.mark.parametrize("retain_trace", [False, True])
def test_uneven_evaluation_budget_ends_with_a_short_final_round_that_keeps_its_snapshot(
    route: str, mode: SnapshotMode, retain_trace: bool
) -> None:
    """Two-design rounds under a three-design budget end after a final one-design round.

    The budget is not a multiple of the batch size. Truncating the second batch spends
    the budget exactly and never exceeds it. All three trainers apply the same stop rule
    before the update, so the live event of the final round already carries its
    pre-update snapshot, and final_checkpoint holds that same round.
    """
    events: list[Record] = []
    result = uneven_budget_run(
        route, snapshot_policy(mode, cadence=10), events, retain_trace=retain_trace
    )
    assert result.stop_reason == "evaluation_budget"
    # Round one evaluates two designs and round two one design: 2 + 1 = 3 = budget.
    assert result.evaluated_rows == 3
    assert result.completed_rounds == 2
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)
    assert [event.iteration for event in events] == [1, 2]
    # Round one is off cadence and not final, so it keeps no snapshot.
    assert snapshot_designs(events[0], mode) is None
    # The final round keeps the model fitted before its update: x = 0, 0.3, and 0.2.
    assert_allclose(snapshot_designs(events[1], mode), [[0.0], [0.3], [0.2]], atol=1e-12)
    checkpoint = result.final_checkpoint
    assert checkpoint is not None
    assert checkpoint.iteration == 2
    assert_allclose(snapshot_designs(checkpoint, mode), [[0.0], [0.3], [0.2]], atol=1e-12)
    assert len(result.iterations) == (2 if retain_trace else 0)
