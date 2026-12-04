# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test active-learning snapshot retention and final checkpoints in every trainer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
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
from designoptpy.surrogate.active_learning import BayesianUncertaintyIteration
from designoptpy.surrogate.classification import SvmActiveLearningIteration
from designoptpy.surrogate.top_down import TopDownIteration

UNIT_BOX = Box([0.0], [1.0])
# Labels of the controlled resumed classifiers: feasible when the response is <= 0.5.
AT_MOST_HALF = ClassificationPredicate("performance", -np.inf, 0.5)
Record = TopDownIteration | BayesianUncertaintyIteration | SvmActiveLearningIteration
Result = TopDownActiveLearningResult | BayesianUncertaintyResult | SvmActiveLearningResult


# The update method changes the model in place,
# so saved earlier rows prove an independent copy.
class ResponseModel:
    """Retain observations and predict y = x in every output with unit uncertainty."""

    def __init__(self) -> None:
        """Start with no retained designs or measures."""
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Retain copies of the observations and return this model."""
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Append the new observations and refit in place."""
        if self.design_samples is None or self.measures is None:
            raise RuntimeError("fit required")
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the mean x in every fitted output column with unit uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.repeat(np.asarray(designs, dtype=float)[:, :1], columns, axis=1)
        return Prediction(mean, np.ones_like(mean))


class NoCopyResponseModel(ResponseModel):
    """Represent a valid predictor that cannot provide full-state snapshots."""

    def __deepcopy__(self, _: dict[int, object]) -> Never:
        """Reject state copies, so only modes without model copies work."""
        raise TypeError("model state cannot be copied")


@dataclass
class BoundaryClassifier:
    """Retain labels and predict the analytic decision score x - 0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return the decision scores x - 0.5 and the labels score >= 0."""
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


class NoCopyBoundaryClassifier(BoundaryClassifier):
    """Represent a valid classifier whose complete state cannot be copied."""

    def __deepcopy__(self, _: dict[int, object]) -> Never:
        """Reject state copies, so only modes without model copies work."""
        raise TypeError("classifier state cannot be copied")


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_options: dict[str, float] | None,
    one_options: dict[str, float] | None,
) -> BoundaryClassifier:
    """Retain copies of the supplied observations as the controlled classifier."""
    return BoundaryClassifier(designs.copy(), labels.copy())


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the analytic response y = x."""
    return designs[:, :1]


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail when a test expects no physical evaluation."""
    raise AssertionError("unexpected physical evaluation")


def paired_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return a pool that alternates the observed design 0.25 and the novel 0.75."""
    return np.resize(np.array([[0.25], [0.75]]), (count, 1))


def keep_starts(
    acquisition: Callable[[FloatArray], FloatArray],
    box: Box,
    starts: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the sampled starts unchanged, so ranking alone selects the designs."""
    return starts.copy()


def design_snapshotter(model: ResponseModel) -> FloatArray | None:
    """Save a copy of the training designs as the model parameters."""
    return None if model.design_samples is None else model.design_samples.copy()


def snapshot_policy(
    mode: SnapshotMode, *, retain_final: bool = True, cadence: int = 3
) -> ActiveLearningSnapshotPolicy:
    """Return a policy that saves the training designs as parameters in parameter mode."""
    return ActiveLearningSnapshotPolicy(
        mode,
        cadence=cadence,
        retain_final=retain_final,
        parameter_snapshotter=design_snapshotter if mode is SnapshotMode.PARAMETERS else None,
    )


def snapshot_designs(record: Record, mode: SnapshotMode) -> FloatArray | None:
    """Return the pre-update training designs that the snapshot mode saved, or None."""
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

    Parameters
    ----------
    route : str
        Trainer: ``"top_down"``, ``"bayesian"``, or any other value for the classifier.
    copyable : bool, default=True
        Whether the resumed model permits full-state deep copies.
    """
    # Every route resumes from x = 0 and proposes the same novel designs in each round.
    # Bayesian learning proposes one design for each of its two outputs.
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
    )


def test_snapshot_policy_retention_follows_cadence_and_the_final_update() -> None:
    """Each snapshot mode keeps the first, on-cadence, and requested final pre-update states."""
    with pytest.raises(ValueError, match="parameter_snapshotter"):
        ActiveLearningSnapshotPolicy(SnapshotMode.PARAMETERS)
    with pytest.raises(ValueError, match="cadence"):
        ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=0)
    no_final = ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=2, retain_final=False)
    # Cadence 2 over five updates keeps update 1 (the initial model), updates 2 and 4,
    # and the final update 5 unless retain_final is false.
    assert [index for index in range(1, 6) if no_final.retains_update(index, 5)] == [1, 2, 4]

    def run(**options: ActiveLearningSnapshotPolicy) -> TopDownActiveLearningResult:
        """Run five controlled top-down updates with the given snapshot options."""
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
    # The model before update k holds one initial row plus one row per earlier update.
    assert [
        None
        if record.model_parameters_before_update is None
        else record.model_parameters_before_update["training_rows"]
        for record in parameters.iterations
    ] == [1, 2, None, 4, 5]
    checkpoints = run(
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=2)
    )
    assert [
        None
        if record.model_before_update is None
        else record.model_before_update.design_samples.shape[0]
        for record in checkpoints.iterations
    ] == [1, 2, None, 4, 5]
    assert checkpoints.snapshot_policy.mode is SnapshotMode.CHECKPOINTS
    full = run(snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.FULL_MODELS))
    assert all(record.model_before_update is not None for record in full.iterations)
    assert full.snapshot_policy.mode is SnapshotMode.FULL_MODELS


def test_default_snapshot_policy_keeps_every_preupdate_model() -> None:
    """The default policy keeps an independent copy of every pre-update model."""
    result = train_bayesian_uncertainty(
        response,
        UNIT_BOX,
        iterations=1,
        initial_model=ResponseModel().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
        batch_size=2,
        sampling_function=lambda box, count, rng: np.linspace(0.25, 0.75, count)[:, None],
        optimizer=keep_starts,
    )
    snapshot = result.iterations[0].model_before_update
    assert snapshot is not None
    assert snapshot is not result.model
    # The live model changes in place, so the saved designs 0 and 1 prove a copy.
    assert_allclose(snapshot.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert result.options.snapshot_policy.mode is SnapshotMode.FULL_MODELS


def test_bayesian_snapshot_cadence_retains_checkpoints_and_final_update() -> None:
    """Bayesian checkpoints with cadence 2 also keep the actual final update."""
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
    )
    # Update 1 holds the initial model, update 2 is on the cadence, and update 3 is final.
    assert [record.model_before_update is not None for record in result.iterations] == [
        True,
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
    """An off-cadence budget stop keeps its pre-update state only with retain_final."""
    # A two-row budget gives two one-design updates. The second is off the cadence 3.
    starts = iter((np.array([[0.5]]), np.array([[0.75]])))
    result = train_bayesian_uncertainty(
        lambda x: x,
        UNIT_BOX,
        initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
        iterations=4,
        batch_size=1,
        sampling_function=lambda box, count, rng: next(starts),
        optimizer=keep_starts,
        max_evaluations=2,
        snapshot_policy=snapshot_policy(mode, retain_final=retain_final),
    )
    assert result.stop_reason == "evaluation-budget"
    assert_allclose(snapshot_designs(result.iterations[0], mode), [[0.25]], atol=1e-12)
    saved = snapshot_designs(result.iterations[-1], mode)
    if retain_final:
        assert_allclose(saved, [[0.25], [0.5]], atol=1e-12)
    else:
        assert saved is None


@pytest.mark.parametrize("route", ["bayesian", "top_down"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_rounds_without_an_update_keep_no_snapshot(route: str, mode: SnapshotMode) -> None:
    """Bayesian and top-down rounds without a model update keep no snapshot or checkpoint."""
    # Every proposal is the known design 0.25, so no round updates the model.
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
        )
        expected_stop, expected_rounds = "no-novel-designs", 1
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
        )
        expected_stop, expected_rounds = "iterations-completed", 4
    assert result.stop_reason == expected_stop
    assert len(result.iterations) == expected_rounds
    assert all(snapshot_designs(record, mode) is None for record in result.iterations)
    assert result.final_checkpoint is None


@pytest.mark.parametrize("stop", ["evaluation-budget", "no-novel-designs"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_classifier_sparse_final_snapshot_follows_the_last_refit(
    stop: str, mode: SnapshotMode
) -> None:
    """A later empty classifier round keeps the checkpoint of the last actual refit."""
    # The only novel candidate is 0.75, so round one refits once. Without a budget,
    # round two finds no novel design, keeps no snapshot, and stops.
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
        sampling_function=paired_sampler,
        max_evaluations=1 if stop == "evaluation-budget" else None,
        snapshot_policy=snapshot_policy(mode),
    )
    assert result.stop_reason == stop
    assert len(result.iterations) == (1 if stop == "evaluation-budget" else 2)
    assert result.final_checkpoint is not None
    # Both runs keep the classifier from before the refit, trained on 0.25.
    assert_allclose(snapshot_designs(result.final_checkpoint, mode), [[0.25]], atol=1e-12)
    if stop == "no-novel-designs":
        assert snapshot_designs(result.iterations[-1], mode) is None


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_final_update_before_a_round_without_a_novel_design_keeps_its_checkpoint(
    route: str, mode: SnapshotMode
) -> None:
    """retain_final keeps an off-cadence final update that an empty round follows."""
    # Proposals 0.5 and 0.75 are novel. The repeated 0.75 makes round three empty.
    proposals = iter(np.array([[[0.5]], [[0.75]], [[0.75]], [[0.75]]]))
    policy = snapshot_policy(mode, cadence=10)
    result: Result
    if route == "top_down":
        result = train_top_down(
            ResponseModel,
            response,
            np.empty((0, 1)),
            UNIT_BOX,
            initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
            upper_limits=0.5,
            iterations=3,
            individual_limit_cadence=np.inf,
            limit_strategy=lambda request: CandidateSelection(next(proposals), [1.0]),
            snapshot_policy=policy,
        )
    elif route == "bayesian":
        result = train_bayesian_uncertainty(
            response,
            UNIT_BOX,
            initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
            iterations=4,
            batch_size=1,
            sampling_function=lambda box, count, rng: next(proposals),
            optimizer=keep_starts,
            snapshot_policy=policy,
        )
    else:
        # The empty round draws its pool and its larger retry pool from the last entry.
        result = train_svm_active(
            response,
            UNIT_BOX,
            None,
            0.5,
            initial_model=BoundaryClassifier(np.array([[0.25]]), np.array([True])),
            resume_predicate=AT_MOST_HALF,
            classifier_trainer=fit_boundary_classifier,
            iterations=4,
            candidate_count=1,
            sampling_function=lambda box, count, rng: np.resize(next(proposals), (count, 1)),
            snapshot_policy=policy,
        )
    assert result.completed_rounds == 2
    # With cadence 10 only update 1 keeps a trace snapshot.
    # Update 2 was not known as final when it ran.
    assert [snapshot_designs(record, mode) is not None for record in result.iterations] == [
        True,
        False,
        False,
    ]
    checkpoint = result.final_checkpoint
    assert checkpoint is not None
    assert checkpoint.iteration == 2
    # The final checkpoint is round two, with the model trained on 0.25 and 0.5.
    assert_allclose(snapshot_designs(checkpoint, mode), [[0.25], [0.5]], atol=1e-12)


def test_top_down_empty_final_round_keeps_a_record_without_a_checkpoint() -> None:
    """An empty final top-down round keeps its record, adds no checkpoint, and completes."""
    result = train_top_down(
        ResponseModel,
        forbidden,
        np.empty((0, 1)),
        UNIT_BOX,
        initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
        upper_limits=0.5,
        iterations=1,
        individual_limit_cadence=np.inf,
        # The limit strategy returns no design, so the round does not update the model.
        limit_strategy=lambda request: CandidateSelection(np.empty((0, 1))),
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=3),
    )
    assert result.stop_reason == "iterations-completed"
    assert len(result.iterations) == 1
    assert result.iterations[-1].model_before_update is None
    assert result.final_checkpoint is None


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.METRICS_ONLY, SnapshotMode.PARAMETERS])
def test_modes_without_model_copies_accept_noncopyable_models(
    route: str, mode: SnapshotMode
) -> None:
    """Metrics and parameter modes never copy a noncopyable model, also at the final update."""
    snapshot_rows: list[int] = []

    def count_snapshot(model: ResponseModel | BoundaryClassifier) -> int:
        """Record the training-row count of each requested parameter snapshot."""
        assert model.design_samples is not None
        snapshot_rows.append(model.design_samples.shape[0])
        return snapshot_rows[-1]

    policy = ActiveLearningSnapshotPolicy(
        mode,
        cadence=10,
        retain_final=False,
        parameter_snapshotter=count_snapshot if mode is SnapshotMode.PARAMETERS else None,
    )
    events: list[Record] = []
    result = uneven_budget_run(route, policy, events, retain_trace=False, copyable=False)
    assert result.stop_reason == "evaluation-budget"
    assert result.final_checkpoint is None
    assert [event.iteration for event in events] == [1, 2]
    # Without retain_final, cadence 10 snapshots only update 1, which holds one row.
    assert snapshot_rows == ([1] if mode is SnapshotMode.PARAMETERS else [])
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.CHECKPOINTS, SnapshotMode.PARAMETERS])
@pytest.mark.parametrize("retain_trace", [False, True])
def test_uneven_evaluation_budget_ends_with_a_short_final_round_that_keeps_its_snapshot(
    route: str, mode: SnapshotMode, retain_trace: bool
) -> None:
    """A short budget-limited final batch stays within budget and keeps its live snapshot."""
    # Every trainer truncates the last batch to the budget and stops before the update,
    # so the live event of the final update already carries its snapshot.
    events: list[Record] = []
    result = uneven_budget_run(
        route, snapshot_policy(mode, cadence=10), events, retain_trace=retain_trace
    )
    assert result.stop_reason == "evaluation-budget"
    # Round one evaluates two designs and round two one design: 2 + 1 = 3 = budget.
    assert result.evaluated_rows == 3
    assert result.completed_rounds == 2
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)
    assert [event.iteration for event in events] == [1, 2]
    # Round one is the first update, so it keeps the initial model with x = 0 only.
    assert_allclose(snapshot_designs(events[0], mode), [[0.0]], atol=1e-12)
    # The final round keeps the model fitted before its update: x = 0, 0.3, and 0.2.
    assert_allclose(snapshot_designs(events[1], mode), [[0.0], [0.3], [0.2]], atol=1e-12)
    checkpoint = result.final_checkpoint
    assert checkpoint is not None
    assert checkpoint.iteration == 2
    assert_allclose(snapshot_designs(checkpoint, mode), [[0.0], [0.3], [0.2]], atol=1e-12)
    assert len(result.iterations) == (2 if retain_trace else 0)
