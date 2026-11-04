# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test active-learning snapshot retention and final checkpoints in every trainer.

A snapshot is an independent saved copy of model state or of selected model parameters,
taken before a round updates the model. The snapshot mode and the cadence select the
updates that keep one. The cadence counts completed updates. The final update can keep
one as the final checkpoint. A round without an update keeps none.
The controlled models change in place during updates, so a saved design matrix that
keeps its earlier rows proves an independent copy.
"""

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


class ResponseModel:
    """Retain observations and predict y = x in every output with unit uncertainty.

    The ``update`` method changes this model in place, so only an independent copy keeps
    earlier state.
    """

    def __init__(self) -> None:
        """Initialize empty retained designs and measures without numerical fitting.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Own the fitted observations so later updates can change model state.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        ResponseModel
            This instance after accepting the supplied observations.
        """
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Append newly evaluated rows and refit the retained state.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        ResponseModel
            Append newly evaluated rows and refit the retained state.
        """
        if self.design_samples is None or self.measures is None:
            raise RuntimeError("fit required")
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the analytic mean x in every fitted output column with unit uncertainty.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The analytic mean x in every fitted output column with unit uncertainty.
        """
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.repeat(np.asarray(designs, dtype=float)[:, :1], columns, axis=1)
        return Prediction(mean, np.ones_like(mean))


class NoCopyResponseModel(ResponseModel):
    """Represent a valid predictor that cannot provide full-state snapshots."""

    def __deepcopy__(self, _: dict[int, object]) -> Never:
        """Reject state copies so modes without snapshots must remain usable.

        Parameters
        ----------
        _ : dict[int, object]
            Unused protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        Never
            Does not return. Raises TypeError when invoked.

        Raises
        ------
        TypeError
            The deliberate failure occurs whenever this callback is invoked.
        """
        raise TypeError("model state cannot be copied")


@dataclass
class BoundaryClassifier:
    """Retain labels and predict the analytic decision score x - 0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return finite decision scores and their predicted binary labels.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        ClassificationPrediction
            Boolean labels and signed decision scores, with one entry per query row.
        """
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


class NoCopyBoundaryClassifier(BoundaryClassifier):
    """Represent a valid classifier whose complete state cannot be copied."""

    def __deepcopy__(self, _: dict[int, object]) -> Never:
        """Reject full-state copying outside modes that explicitly request it.

        Parameters
        ----------
        _ : dict[int, object]
            Unused protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        Never
            Does not return. Raises TypeError when invoked.

        Raises
        ------
        TypeError
            The deliberate failure occurs whenever this callback is invoked.
        """
        raise TypeError("classifier state cannot be copied")


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_options: dict[str, float] | None,
    one_options: dict[str, float] | None,
) -> BoundaryClassifier:
    """Retain the supplied observations as the controlled classifier.

    Parameters
    ----------
    designs : FloatArray
        Design coordinates with one row per sample and one column per coordinate.
    labels : BoolArray
        Boolean observation labels aligned with the design rows.
    two_options : dict[str, float] | None
        Optional two-class classifier settings accepted by the trainer protocol.
    one_options : dict[str, float] | None
        Optional one-class classifier settings accepted by the trainer protocol.

    Returns
    -------
    BoundaryClassifier
        Controlled classifier retaining copies of the supplied designs and Boolean labels.
    """
    return BoundaryClassifier(designs.copy(), labels.copy())


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the controlled analytic response y = x for every proposed row.

    Parameters
    ----------
    designs : FloatArray
        Design coordinates with one row per sample and one column per coordinate.

    Returns
    -------
    FloatArray
        ``designs[:, :1]``.
    """
    return designs[:, :1]


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if physical evaluation runs after a required boundary rejection.

    Parameters
    ----------
    *args : object
        Positional collaborator arguments accepted by the deliberate rejection sentinel.
    **kwargs : object
        Keyword collaborator arguments accepted by the deliberate rejection sentinel.

    Returns
    -------
    Never
        Does not return. Raises AssertionError when invoked.

    Raises
    ------
    AssertionError
        The deliberate failure occurs whenever this callback is invoked.
    """
    raise AssertionError("unexpected physical evaluation")


def paired_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return a two-point pool whose first row is the observed design 0.25.

    Parameters
    ----------
    box : Box
        Finite closed design bounds with matching lower and upper coordinate widths.
    count : int
        Requested number of rows; positive unless the case explicitly checks an empty or invalid
        count.
    rng : np.random.Generator
        Caller-owned NumPy random generator; deterministic fixtures leave it unused.

    Returns
    -------
    FloatArray
        ``np.resize(np.array([[0.25], [0.75]]), (count, 1))``.
    """
    return np.resize(np.array([[0.25], [0.75]]), (count, 1))


def keep_starts(
    acquisition: Callable[[FloatArray], FloatArray],
    box: Box,
    starts: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the sampled starts so that ranking alone selects the designs.

    Parameters
    ----------
    acquisition : Callable[[FloatArray], FloatArray]
        Callback that returns one acquisition score per design row.
    box : Box
        Finite closed design bounds with matching lower and upper coordinate widths.
    starts : FloatArray
        Finite real coordinate matrix containing one optimizer start per row.
    rng : np.random.Generator
        Caller-owned NumPy random generator; deterministic fixtures leave it unused.

    Returns
    -------
    FloatArray
        ``starts.copy()``.
    """
    return starts.copy()


def design_snapshotter(model: ResponseModel) -> FloatArray | None:
    """Save the training designs as the model parameters.

    Parameters
    ----------
    model : ResponseModel
        Fitted model whose retained design rows supply the snapshot data.

    Returns
    -------
    FloatArray | None
        ``None if model.design_samples is None else model.design_samples.copy()``, using the
        controlled values described above.
    """
    return None if model.design_samples is None else model.design_samples.copy()


def snapshot_policy(
    mode: SnapshotMode, *, retain_final: bool = True, cadence: int = 3
) -> ActiveLearningSnapshotPolicy:
    """Return a policy that saves training designs as parameters in parameter mode.

    Parameters
    ----------
    mode : SnapshotMode
        Snapshot retention mode whose stored representation is inspected.
    retain_final : bool, default=True
        Whether to retain the actual final update even when it falls off the cadence.
    cadence : int, default=3
        Positive interval between retained checkpoints or parameter snapshots.

    Returns
    -------
    ActiveLearningSnapshotPolicy
        A policy that saves training designs as parameters in parameter mode.
    """
    return ActiveLearningSnapshotPolicy(
        mode,
        cadence=cadence,
        retain_final=retain_final,
        parameter_snapshotter=design_snapshotter if mode is SnapshotMode.PARAMETERS else None,
    )


def snapshot_designs(record: Record, mode: SnapshotMode) -> FloatArray | None:
    """Return the pre-update training designs that the snapshot mode saved, or None.

    Parameters
    ----------
    record : Record
        Iteration or logging record whose saved data or message is inspected.
    mode : SnapshotMode
        Snapshot retention mode whose stored representation is inspected.

    Returns
    -------
    FloatArray | None
        ``None if model is None else np.asarray(model.design_samples)``, using the controlled values
        described above.

    Notes
    -----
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

    Parameters
    ----------
    route : str
        Trainer route: top_down, bayesian, or classifier, as selected by the calling test.
    policy : ActiveLearningSnapshotPolicy
        Snapshot policy controlling independent saved model state and parameter evidence.
    events : list[Record]
        Mutable list that receives each completed iteration record.
    retain_trace : bool, default=True
        Whether to retain iteration records in addition to streaming them.
    copyable : bool, default=True
        Whether the resumed model permits full-state deep copies.

    Returns
    -------
    Result
        Run two-design rounds under a budget of three new evaluations.

    Notes
    -----
    Every route resumes from one observation at x = 0 and proposes the same two novel designs in
    each round. Top-down uses one controlled strategy call per round. Bayesian learning proposes one
    design for each of two outputs. The classifier selects two designs per round. The learning
    decisions stay inside each real trainer.
    """
    rounds = iter(ROUND_DESIGNS)
    initial = np.array([[0.0]])
    if route == "top_down":
        model_type = ResponseModel if copyable else NoCopyResponseModel

        def strategy(request: CandidateRequest) -> CandidateSelection:
            """Propose the next controlled pair of novel designs.

            Parameters
            ----------
            request : CandidateRequest
                Candidate request containing the model, bounds, response region, generator, and
                eligibility controls.

            Returns
            -------
            CandidateSelection
                ``CandidateSelection(designs, np.ones(designs.shape[0]))``, using the controlled
                values described above.
            """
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


def test_snapshot_policy_retention_follows_cadence_and_the_final_update() -> None:
    """Parameter, checkpoint, and full-model policies retain the documented updates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With cadence 2 over five updates, parameters and checkpoints keep the first update
    (the initial model), updates 2 and 4, and the final update 5 unless retain_final is
    false. The model before update k holds one initial row plus one row per earlier update.

    Regression: Prevent sparse snapshot policies from dropping initial, cadence, or requested
    final pre-update state.
    """
    with pytest.raises(ValueError, match="parameter_snapshotter"):
        ActiveLearningSnapshotPolicy(SnapshotMode.PARAMETERS)
    with pytest.raises(ValueError, match="cadence"):
        ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=0)
    no_final = ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=2, retain_final=False)
    assert [index for index in range(1, 6) if no_final.retains_update(index, 5)] == [1, 2, 4]

    def run(**options: ActiveLearningSnapshotPolicy) -> TopDownActiveLearningResult:
        """Run five controlled top-down updates with the supplied snapshot options.

        Parameters
        ----------
        **options : ActiveLearningSnapshotPolicy
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        TopDownActiveLearningResult
            Run five controlled top-down updates with the supplied snapshot options.
        """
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
    """The default policy (cadence 1) keeps an independent pre-update model.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The live model changes in place, so the saved designs 0 and 1 prove a copy.

    Regression: Prevent default snapshots from aliasing a model that later updates in place.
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


def test_bayesian_snapshot_cadence_retains_checkpoints_and_final_update() -> None:
    """Checkpoints with cadence 2 over three updates keep updates 1, 2, and the final 3.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first update holds the initial model, update 2 is on the cadence, and update 3 is the final
    update.

    Regression: Prevent Bayesian checkpoint cadence from dropping the actual final update.
    """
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
    """Snapshot retention follows the completed budget-limited final update.

    Parameters
    ----------
    mode : SnapshotMode
        Case value: ``SnapshotMode.PARAMETERS``, ``SnapshotMode.CHECKPOINTS``.
    retain_final : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A two-row budget gives two one-design updates. The first update always keeps the initial model.
    The second update is off the cadence 3, so only retain_final keeps it. The model update changes
    the live model, so the saved designs prove a copy.

    Regression: Prevent an off-cadence evaluation-budget stop from dropping requested final
    pre-update state.
    """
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
        logging_level="off",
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
    """Both regression trainers copy no unchanged model into the record of an empty round.

    Parameters
    ----------
    route : str
        Case value: ``'bayesian'``, ``'top_down'``.
    mode : SnapshotMode
        Case value: ``SnapshotMode.PARAMETERS``, ``SnapshotMode.CHECKPOINTS``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every proposal is the known design 0.25. The Bayesian trainer stops at its first empty round.
    The top-down trainer continues through its four rounds. No round updates the model, so no record
    holds a snapshot and no final checkpoint exists. A round without an update keeps no model in
    its record.

    Regression: Prevent empty rounds from retaining unchanged model snapshots or inventing final
    checkpoints.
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
            logging_level=None,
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
    """Sparse classifier snapshots retain the pre-update data of the last refit.

    Parameters
    ----------
    stop : str
        Case value: ``'evaluation-budget'``, ``'no-novel-designs'``.
    mode : SnapshotMode
        Case value: ``SnapshotMode.PARAMETERS``, ``SnapshotMode.CHECKPOINTS``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The only novel candidate is 0.75, so round one refits once. A one-row budget then stops the run.
    Without a budget, round two finds no novel candidate after the retry, keeps a record without a
    snapshot, and stops. Both runs keep the classifier before the refit, trained on 0.25, as the
    final checkpoint.

    Regression: Prevent a later empty classifier round from replacing the checkpoint of its last
    actual refit.
    """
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
        logging_level="off",
    )
    assert result.stop_reason == stop
    assert len(result.iterations) == (1 if stop == "evaluation-budget" else 2)
    assert result.final_checkpoint is not None
    assert_allclose(snapshot_designs(result.final_checkpoint, mode), [[0.25]], atol=1e-12)
    if stop == "no-novel-designs":
        assert snapshot_designs(result.iterations[-1], mode) is None


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS])
def test_final_update_before_a_round_without_a_novel_design_keeps_its_checkpoint(
    route: str, mode: SnapshotMode
) -> None:
    """retain_final keeps an off-cadence final update that an empty round follows.

    Parameters
    ----------
    route : str
        Case value: ``'top_down'``, ``'bayesian'``, ``'svm'``.
    mode : SnapshotMode
        Case value: ``SnapshotMode.PARAMETERS``, ``SnapshotMode.CHECKPOINTS``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each run resumes from x = 0.25 and proposes 0.5, then 0.75, then the known 0.75. The first
    update keeps the initial model. The second update is off the cadence 10 and was not known as
    final when it ran. Round three finds no novel design. The top-down trainer completes its
    three iterations, and the other trainers stop. The final checkpoint is round two with the
    model trained on 0.25 and 0.5. The trace records follow the cadence, so only round one
    holds a snapshot, and the empty round holds none.

    Regression: Prevent a later empty round from losing an off-cadence final-update checkpoint.
    """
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
            logging_level=None,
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
            logging_level="off",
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
            logging_level="off",
        )
    assert result.completed_rounds == 2
    assert [snapshot_designs(record, mode) is not None for record in result.iterations] == [
        True,
        False,
        False,
    ]
    checkpoint = result.final_checkpoint
    assert checkpoint is not None
    assert checkpoint.iteration == 2
    assert_allclose(snapshot_designs(checkpoint, mode), [[0.25], [0.5]], atol=1e-12)


def test_top_down_empty_final_round_keeps_a_record_without_a_checkpoint() -> None:
    """An empty last iteration keeps its record but no model, and the run completes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The limit strategy is asked for a design and returns none, so the round is empty. It does not
    update the model, so it holds no snapshot and no final checkpoint.

    Regression: Prevent an empty final top-down round from inventing a checkpoint or changing
    completion status.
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
    assert result.stop_reason == "iterations-completed"
    assert len(result.iterations) == 1
    assert result.iterations[-1].model_before_update is None
    assert result.final_checkpoint is None


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.METRICS_ONLY, SnapshotMode.PARAMETERS])
def test_modes_without_model_copies_accept_noncopyable_models(
    route: str, mode: SnapshotMode
) -> None:
    """Metrics and parameter modes never copy the model, also when an update is final.

    Parameters
    ----------
    route : str
        Case value: ``'top_down'``, ``'bayesian'``, ``'svm'``.
    mode : SnapshotMode
        Case value: ``SnapshotMode.METRICS_ONLY``, ``SnapshotMode.PARAMETERS``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With cadence 10 and retain_final=False, parameter mode calls its snapshotter only for the first
    update, whose pre-update model holds the one initial row. The second, final update is off the
    cadence, so it calls nothing. Metrics mode calls nothing.

    Regression: Prevent metrics and parameter modes from copying noncopyable live models.
    """
    snapshot_rows: list[int] = []

    def count_snapshot(model: ResponseModel | BoundaryClassifier) -> int:
        """Record the training-row count of each requested parameter snapshot.

        Parameters
        ----------
        model : ResponseModel | BoundaryClassifier
            Fitted model whose retained design rows supply the snapshot data.

        Returns
        -------
        int
            ``snapshot_rows[-1]``.
        """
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
    assert snapshot_rows == ([1] if mode is SnapshotMode.PARAMETERS else [])
    assert_allclose(result.design_samples, [[0.0], [0.3], [0.2], [0.6]], atol=1e-12)


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
@pytest.mark.parametrize("mode", [SnapshotMode.CHECKPOINTS, SnapshotMode.PARAMETERS])
@pytest.mark.parametrize("retain_trace", [False, True])
def test_uneven_evaluation_budget_ends_with_a_short_final_round_that_keeps_its_snapshot(
    route: str, mode: SnapshotMode, retain_trace: bool
) -> None:
    """Two-design rounds under a three-design budget end after a final one-design round.

    Parameters
    ----------
    route : str
        Case value: ``'top_down'``, ``'bayesian'``, ``'svm'``.
    mode : SnapshotMode
        Case value: ``SnapshotMode.CHECKPOINTS``, ``SnapshotMode.PARAMETERS``.
    retain_trace : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The budget is not a multiple of the batch size. Truncating the second batch spends the budget
    exactly and never exceeds it. All three trainers apply the same stop rule before the update.
    The live event of the final update therefore already carries its pre-update snapshot, and
    final_checkpoint holds that same round. The first update keeps the initial model for every
    finite cadence.

    Regression: Prevent a short budget-limited final batch from exceeding budget or losing its
    live final snapshot.
    """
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
