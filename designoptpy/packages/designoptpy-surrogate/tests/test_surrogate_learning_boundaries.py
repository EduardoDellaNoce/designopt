# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the shared active-learning rules for evaluation eligibility, budgets, and traces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import MappingResult
from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    BayesianUncertaintyOptions,
    BayesianUncertaintyResult,
    CandidateRequest,
    CandidateSelection,
    ClassificationPredicate,
    ClassificationPrediction,
    GaussianProcessSurrogate,
    LearningStopReason,
    LinearSurrogate,
    Prediction,
    SvmActiveLearningResult,
    TopDownActiveLearningResult,
    find_uncertainty_score,
    train_active,
    train_bayesian_uncertainty,
    train_svm_active,
    train_top_down,
    train_top_down_mapping,
)
from designoptpy.surrogate.active_learning import BayesianUncertaintyIteration
from designoptpy.surrogate.top_down import TopDownIteration

UNIT_BOX = Box([0.0], [1.0])
Result = TopDownActiveLearningResult | BayesianUncertaintyResult | SvmActiveLearningResult


class ResponseModel:
    """Retain observations in place and predict y = x in every output with unit uncertainty."""

    def __init__(self) -> None:
        """Start with no retained observations."""
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Retain copies of the observations."""
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Append the new rows to the retained observations."""
        if self.design_samples is None or self.measures is None:
            raise RuntimeError("fit required")
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the mean x in every output with unit uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.repeat(np.asarray(designs, dtype=float)[:, :1], columns, axis=1)
        return Prediction(mean, np.ones_like(mean))


@dataclass
class BoundaryClassifier:
    """Retain labels and predict the analytic decision score x - 0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return the labels and the decision scores x - 0.5."""
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_options: dict[str, int] | None,
    one_options: dict[str, int] | None,
) -> BoundaryClassifier:
    """Return a ``BoundaryClassifier`` with copies of the observations; ignore the options."""
    return BoundaryClassifier(designs.copy(), labels.copy())


@dataclass
class FormulaSurrogate:
    """Retain observations and predict the analytic response 1 + 2x with latent uncertainty."""

    design_samples: FloatArray | None = None
    measures: FloatArray | None = None
    drop_old_rows: bool = False

    def fit(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Retain copies of the observations."""
        self.design_samples = designs.copy()
        self.measures = measures.copy()
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Return a model with all rows, or with only the new rows if ``drop_old_rows``."""
        if self.drop_old_rows:
            return FormulaSurrogate(drop_old_rows=True).fit(designs, measures)
        assert self.design_samples is not None and self.measures is not None
        return FormulaSurrogate().fit(
            np.vstack((self.design_samples, designs)), np.vstack((self.measures, measures))
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the mean 1 + 2x in every output with unit latent uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(1 + 2 * designs[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean), uncertainty_kind="latent")


class ObservedMapping:
    """Evaluate the analytic response 1 + 2x and retain physically observed designs."""

    def __init__(self) -> None:
        """Start with no evaluated batches."""
        self.observed: list[FloatArray] = []

    def __call__(self, designs: FloatArray) -> MappingResult:
        """Record the batch and return the performance 1 + 2x."""
        self.observed.append(designs.copy())
        return MappingResult(1 + 2 * designs[:, :1], None)

    def measure(self, designs: FloatArray) -> FloatArray:
        """Return the performance of ``__call__`` as a plain array."""
        result = self(designs).performance
        assert result is not None
        return result


def response(designs: FloatArray) -> FloatArray:
    """Return the response y = x."""
    return designs[:, :1]


def recording_response(evaluated: list[FloatArray]) -> Callable[[FloatArray], FloatArray]:
    """Return the response y = x that appends each evaluated batch to ``evaluated``."""

    def measure(designs: FloatArray) -> FloatArray:
        """Record a copy of the batch and return y = x."""
        evaluated.append(designs.copy())
        return designs[:, :1]

    return measure


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail the test if a physical evaluation runs."""
    raise AssertionError("unexpected physical evaluation")


def paired_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return rows alternating 0.25 and 0.75; the first is the observed design 0.25."""
    return np.resize(np.array([[0.25], [0.75]]), (count, 1))


def keep_starts(
    acquisition: Callable[[FloatArray], FloatArray],
    box: Box,
    starts: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the starts unchanged, so ranking alone selects the designs."""
    return starts.copy()


@pytest.mark.parametrize("workflow", ["topdown", "bayesian"])
def test_regression_workflows_fit_only_the_finite_selected_rows(workflow: str) -> None:
    """Regression fits drop infinite selected rows while the records keep raw infinities."""

    def signed_signals(designs: FloatArray) -> FloatArray:
        """Return -inf below x = 0.5 and +inf otherwise."""
        return np.where(designs[:, :1] < 0.5, -np.inf, np.inf)

    def rejecting_mapping(designs: FloatArray) -> MappingResult:
        """Return performance x, or +inf above 0.6, with signed feasibility signals."""
        performance = np.where(designs[:, :1] > 0.6, np.inf, designs[:, :1])
        return MappingResult(performance, signed_signals(designs))

    def run(mapping: Callable[[FloatArray], MappingResult | FloatArray]) -> Result:
        """Run the selected workflow on the designs 0.25, 0.5, and 0.75 without iterations."""
        options: dict[str, object] = {
            "model_factory": lambda **kwargs: LinearSurrogate(),
            "number_initial_evaluations": 3,
            "iterations": 0,
            "initial_sampling_function": lambda box, count, rng: np.array([[0.25], [0.5], [0.75]]),
        }
        if workflow == "topdown":
            return train_top_down_mapping(mapping, [0.0], [1.0], **options)  # type: ignore[arg-type]
        return train_bayesian_uncertainty(mapping, UNIT_BOX, **options)  # type: ignore[arg-type]

    # Every selected value is infinite, so no finite training row remains.
    with pytest.raises(ValueError, match="no finite training samples"):
        run(signed_signals)
    # The rejected design 0.75 has performance +Inf, so only 0.25 and 0.5 enter the fit.
    result = run(rejecting_mapping)
    assert_allclose(result.design_samples, [[0.25], [0.5]], atol=1e-12)
    assert_allclose(result.measures, [[0.25], [0.5]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.25], [0.5], [0.75]], atol=1e-12)
    assert result.initial_performance is not None
    assert_allclose(result.initial_performance, [[0.25], [0.5], [np.inf]])
    assert result.initial_physical_feasibility is not None
    assert_allclose(result.initial_physical_feasibility, [[-np.inf], [np.inf], [np.inf]])


def test_top_down_preserves_repeated_observations_selected_in_one_batch() -> None:
    """With repeats allowed, top-down evaluates both selected midpoint copies in one batch."""
    mapping = ObservedMapping()
    result = train_top_down(
        FormulaSurrogate,
        mapping.measure,
        np.array([[0.0], [1.0]]),
        Box([0], [1]),
        lower_limits=0,
        upper_limits=4,
        iterations=1,
        allow_repeated_evaluations=True,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.5], [0.5]]), np.ones(2)),
    )
    assert_allclose(np.vstack(mapping.observed), [[0], [1], [0.5], [0.5]], atol=1e-12)
    assert result.evaluated_rows == 4


def test_repeat_count_includes_only_known_rows_that_the_budget_evaluates() -> None:
    """The repeat count includes only known proposals that the budget lets evaluate."""
    designs = np.array([[0.25], [0.5], [0.75]])
    result = train_top_down(
        FormulaSurrogate,
        lambda x: 1.0 + 2.0 * x,
        designs,
        UNIT_BOX,
        upper_limits=4,
        iterations=1,
        individual_limit_cadence=np.inf,
        allow_repeated_evaluations=True,
        max_evaluations=4,
        limit_strategy=lambda request: CandidateSelection(designs),
    )
    # Three initial evaluations leave one of four, so the budget keeps one known proposal.
    record = result.iterations[0]
    assert_allclose(record.selected_designs, [[0.25]], atol=1e-12)
    assert record.repeated_evaluations == 1


def test_bayesian_ledger_remembers_rows_discarded_by_model_updates() -> None:
    """The Bayesian ledger keeps evaluated rows that a model update discarded."""
    mapping = ObservedMapping()
    # The second proposal 0.0 is an initial design that the pruned model no longer holds.
    proposals = iter((np.array([[0.5]]), np.array([[0.0]])))
    result = train_bayesian_uncertainty(
        mapping,
        Box([0], [1]),
        model_factory=lambda **kwargs: FormulaSurrogate(drop_old_rows=True),
        number_initial_evaluations=2,
        initial_sampling_function=lambda box, count, rng: np.array([[0.0], [1.0]]),
        sampling_function=lambda box, count, rng: next(proposals),
        batch_size=1,
        optimizer=keep_starts,
        iterations=2,
    )
    assert_allclose(np.vstack(mapping.observed), [[0], [1], [0.5]], atol=1e-12)
    assert result.stop_reason == "no-novel-designs"
    assert_allclose(result.evaluation_ledger, [[0], [1], [0.5]], atol=1e-12)


@pytest.mark.parametrize("workflow", ["topdown", "topdown_mapping", "bayesian"])
@pytest.mark.parametrize("iterations", [0, 1])
def test_narrowed_proposal_box_retains_broader_observations(workflow: str, iterations: int) -> None:
    """A narrowed proposal box keeps broader history and evaluates only a novel in-box design."""
    mapping = ObservedMapping()
    model = FormulaSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    # The retained rows 0 and 1 lie outside the narrowed box but stay valid evidence.
    box = Box([0.25], [0.75])
    common: dict[str, object] = {
        "initial_model": model,
        "iterations": iterations,
    }

    def select(request: CandidateRequest) -> CandidateSelection:
        """Return the novel in-box design 0.6."""
        return CandidateSelection(np.array([[0.6]]), np.array([1.0]))

    if workflow == "topdown":
        result = train_top_down(
            FormulaSurrogate,
            mapping.measure,
            np.empty((0, 1)),
            box,
            lower_limits=0,
            upper_limits=4,
            limit_strategy=select,
            **common,  # type: ignore[arg-type]
        )
    elif workflow == "topdown_mapping":
        result = train_top_down_mapping(
            mapping,
            box.lower,
            box.upper,
            0,
            4,
            limit_strategy=select,
            **common,  # type: ignore[arg-type]
        )
    else:
        result = train_bayesian_uncertainty(
            mapping,
            box,
            batch_size=1,
            sampling_function=lambda box, count, rng: np.array([[0.6]]),
            optimizer=keep_starts,
            **common,  # type: ignore[arg-type]
        )
    expected_designs = [[0.0], [1.0]] if iterations == 0 else [[0.0], [1.0], [0.6]]
    expected_ledger = [0.0, 1.0]
    if iterations:
        expected_ledger.insert(1, 0.6)
        assert_allclose(np.vstack(mapping.observed), [[0.6]], atol=1e-12)
    else:
        assert not mapping.observed
    assert_allclose(result.design_samples, expected_designs, atol=1e-12)
    assert_allclose(result.model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-12)
    assert_allclose(np.sort(result.evaluation_ledger[:, 0]), expected_ledger, atol=1e-12)
    assert result.evaluated_rows == iterations
    assert result.model_fits == iterations


@pytest.mark.parametrize("workflow", ["topdown", "bayesian"])
def test_narrowed_proposal_box_rejects_new_exterior_candidates(workflow: str) -> None:
    """A narrowed proposal box rejects an exterior proposal before any evaluation."""
    mapping = ObservedMapping()
    model = FormulaSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    box = Box([0.25], [0.75])
    with pytest.raises(ValueError, match="bounds"):
        if workflow == "topdown":
            train_top_down(
                FormulaSurrogate,
                mapping.measure,
                np.empty((0, 1)),
                box,
                initial_model=model,
                lower_limits=0,
                upper_limits=4,
                limit_strategy=lambda *args: CandidateSelection(np.array([[0.9]]), np.array([1.0])),
                iterations=1,
            )
        else:
            train_bayesian_uncertainty(
                mapping,
                box,
                initial_model=model,
                batch_size=1,
                sampling_function=lambda box, count, rng: np.array([[0.5]]),
                optimizer=lambda *args: np.array([[0.9]]),
                iterations=1,
            )
    assert not mapping.observed


@pytest.mark.parametrize("route", ["top", "mapping", "bayesian"])
def test_expensive_evaluation_budget_caps_initialization_at_three(route: str) -> None:
    """An evaluation budget of three caps initialization and later rounds together."""
    evaluated: list[FloatArray] = []
    measure = recording_response(evaluated)
    if route == "top":
        result = train_top_down(
            LinearSurrogate,
            measure,
            np.linspace(0, 1, 10)[:, None],
            UNIT_BOX,
            iterations=3,
            max_evaluations=3,
        )
    elif route == "mapping":
        result = train_top_down_mapping(
            measure,
            np.array([0.0]),
            np.array([1.0]),
            model_factory=LinearSurrogate,
            iterations=3,
            max_evaluations=3,
        )
    else:
        result = train_bayesian_uncertainty(
            measure,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            iterations=3,
            max_evaluations=3,
        )
    assert sum(batch.shape[0] for batch in evaluated) == 3
    assert result.evaluated_rows == 3
    assert result.stop_reason == "evaluation-budget"


@pytest.mark.parametrize("repeat", [False, True])
def test_bayesian_resume_charges_only_actual_new_or_opted_in_noisy_rows(repeat: bool) -> None:
    """Bayesian resume rows are free, and only opted-in repeats consume the budget."""
    evaluated: list[FloatArray] = []
    result = train_bayesian_uncertainty(
        recording_response(evaluated),
        UNIT_BOX,
        initial_model=GaussianProcessSurrogate(optimize_hyperparameters=False).fit(
            np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])
        ),
        iterations=5,
        max_evaluations=3,
        batch_size=1,
        sampling_function=lambda box, count, rng: np.zeros((count, 1)),
        optimizer=keep_starts,
        allow_repeated_evaluations=repeat,
    )
    assert sum(batch.shape[0] for batch in evaluated) == (3 if repeat else 0)
    assert result.evaluated_rows == (3 if repeat else 0)
    assert result.stop_reason == ("evaluation-budget" if repeat else "no-novel-designs")


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("route", ["bayesian", "mapping", "svm"])
def test_noisy_initialization_explicitly_preserves_repeated_observations(
    route: str, repeat: bool
) -> None:
    """Initialization evaluates three identical rows only when repeats are allowed."""
    evaluated: list[FloatArray] = []
    measure = recording_response(evaluated)
    common: dict[str, object] = dict(
        iterations=0,
        number_initial_evaluations=3,
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        allow_repeated_evaluations=repeat,
        max_evaluations=3,
    )
    if route == "bayesian":
        result = train_bayesian_uncertainty(
            measure,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            **common,  # type: ignore[arg-type]
        )
    elif route == "mapping":
        result = train_top_down_mapping(
            measure,
            np.array([0.0]),
            np.array([1.0]),
            model_factory=LinearSurrogate,
            **common,  # type: ignore[arg-type]
        )
    else:
        result = train_svm_active(
            measure,
            UNIT_BOX,
            None,
            0.5,
            classifier_trainer=fit_boundary_classifier,
            **common,  # type: ignore[arg-type]
        )
    expected = 3 if repeat else 1
    assert result.evaluated_rows == expected
    assert sum(rows.shape[0] for rows in evaluated) == expected


def test_basic_learning_stops_at_the_first_all_known_pool() -> None:
    """Basic learning stops at the first all-known pool and counts no completed round."""
    result = train_active(
        ResponseModel,
        response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=5,
        candidate_count=1,
        sampling_function=lambda *_: np.array([[0.0]]),
    )
    assert result.stop_reason == "no-novel-designs"
    assert result.proposal_rounds == 1
    assert result.evaluated_rows == 1
    assert result.completed_rounds == 0


@pytest.mark.parametrize("route", ["bayesian", "svm"])
def test_empty_round_stops_bayesian_and_svm_learning(route: str) -> None:
    """A Bayesian or classifier round without a novel design stops with no-novel-designs."""
    known = np.array([[0.5]])
    result: Result
    if route == "bayesian":
        result = train_bayesian_uncertainty(
            forbidden,
            UNIT_BOX,
            initial_model=ResponseModel().fit(known, known),
            iterations=2,
            batch_size=1,
            sampling_function=lambda box, count, rng: known.copy(),
            optimizer=keep_starts,
        )
    else:
        result = train_svm_active(
            forbidden,
            UNIT_BOX,
            None,
            None,
            initial_model=BoundaryClassifier(known, np.array([True])),
            resume_predicate=ClassificationPredicate("performance", np.nan, np.nan),
            classifier_trainer=fit_boundary_classifier,
            iterations=2,
            candidate_count=1,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        )
    assert result.stop_reason is LearningStopReason.NO_NOVEL_DESIGNS
    # The empty round keeps its record but evaluated nothing, so it is not completed.
    assert result.completed_rounds == 0
    assert result.evaluated_rows == 0
    assert len(result.iterations) == 1
    assert result.elapsed_seconds is not None and result.elapsed_seconds >= 0.0


def test_top_down_continues_after_a_round_without_novel_designs() -> None:
    """Top-down learning continues after a round without novel designs."""
    known = np.array([[0.5]])
    # Top-down cadences can change the sampler, so a later round can find novel designs.
    proposals = iter((known, np.array([[0.25]])))
    result = train_top_down(
        ResponseModel,
        response,
        np.empty((0, 1)),
        UNIT_BOX,
        initial_model=ResponseModel().fit(known, known),
        upper_limits=1.0,
        iterations=2,
        individual_limit_cadence=np.inf,
        limit_strategy=lambda request: CandidateSelection(next(proposals)),
    )
    assert result.stop_reason == "iterations-completed"
    assert [record.selected_designs.shape[0] for record in result.iterations] == [0, 1]
    assert result.completed_rounds == 1
    assert result.evaluated_rows == 1
    assert_allclose(result.design_samples, [[0.5], [0.25]], atol=1e-12)


def test_records_store_the_canonical_measure_choice() -> None:
    """Option and predicate records store the canonical text of ``measure_choice``."""
    # Case, ``-``, and ``_`` do not count in this selector. An integer selector stays as is.
    options = BayesianUncertaintyOptions(measure_choice="PHYSICAL_FEASIBILITY")
    assert options.measure_choice == "physical-feasibility"
    predicate = ClassificationPredicate("physicalfeasibility", np.array([0.0]), np.array([1.0]))
    assert predicate.measure_choice == "physical-feasibility"
    assert BayesianUncertaintyOptions(measure_choice=2).measure_choice == 2
    names = "'performance', 'physical-feasibility', 1, or 2"
    for unknown in ("feasibility", "solution"):
        with pytest.raises(ValueError, match=names):
            BayesianUncertaintyOptions(measure_choice=unknown)


def test_retain_trace_control_requires_a_bool() -> None:
    """``retain_trace`` accepts only an exact bool and rejects the integer 1."""
    with pytest.raises(TypeError, match="retain_trace"):
        train_top_down(
            ResponseModel,
            response,
            np.array([[0.0]]),
            Box([0], [1]),
            retain_trace=1,  # type: ignore[arg-type]
        )


def test_mapping_streaming_emits_complete_channels_without_retaining_records() -> None:
    """Streamed mapping records keep every output channel while the result keeps no records."""
    records: list[TopDownIteration] = []

    def mapping(designs: FloatArray) -> tuple[FloatArray, FloatArray, dict[str, str]]:
        """Return performance x, 1000 feasibility columns of 2x, and metadata."""
        return designs[:, :1], np.tile(2.0 * designs[:, :1], (1, 1_000)), {"sensor": "controlled"}

    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        upper_limits=0.5,
        model_factory=lambda **_: ResponseModel(),
        number_initial_evaluations=1,
        iterations=1,
        initial_sampling_function=lambda *_: np.array([[0.0]]),
        limit_strategy=lambda _: CandidateSelection(np.array([[0.75]]), np.ones(1)),
        retain_trace=False,
        trace_sink=records.append,
    )
    assert result.iterations == ()
    assert result.completed_rounds == 1
    # The default full-model policy keeps the final round as a checkpoint without a trace.
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == 1
    assert_allclose(records[0].performance, [[0.75]], atol=1e-12)
    # The 1000 physical feasibility columns hold 2x, so x = 0.75 gives 1.5.
    assert_allclose(records[0].physical_feasibility, np.full((1, 1_000), 1.5), atol=1e-12)
    assert records[0].response_metadata["sensor"] == "controlled"


def test_streamed_learning_matches_retained_learning_outcomes() -> None:
    """Streaming without a retained trace keeps the selected designs and completed work."""
    streamed: list[BayesianUncertaintyIteration] = []

    def run(
        retain_trace: bool, sink: Callable[[BayesianUncertaintyIteration], None] | None = None
    ) -> BayesianUncertaintyResult:
        """Run the shared Bayesian problem with the given trace mode."""
        return train_bayesian_uncertainty(
            lambda x: x,
            UNIT_BOX,
            initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
            iterations=1,
            batch_size=2,
            sampling_function=paired_sampler,
            optimizer=keep_starts,
            retain_trace=retain_trace,
            trace_sink=sink,
        )

    retained = run(True)
    streamed_result = run(False, streamed.append)
    assert_allclose(streamed_result.design_samples, retained.design_samples, rtol=0.0, atol=1e-12)
    assert streamed_result.iterations == ()
    assert_allclose(streamed[0].evaluated_designs, [[0.75]], atol=1e-12)
    assert streamed_result.completed_rounds == retained.completed_rounds == 1


def test_workflow_callbacks_receive_their_option_mappings() -> None:
    """Bayesian, classifier, and calibration callbacks receive their configured options."""
    calls: list[tuple[str, int]] = []

    def model_factory(*, model_token: int) -> ResponseModel:
        """Record ``model_token`` and return an unfitted ``ResponseModel``."""
        calls.append(("model", model_token))
        return ResponseModel()

    def sampler(box: Box, count: int, rng: np.random.Generator, *, sample_token: int) -> FloatArray:
        """Record ``sample_token`` and return evenly spaced rows across the box."""
        calls.append(("sample", sample_token))
        return np.linspace(box.lower[0], box.upper[0], count)[:, None]

    def optimizer(
        acquisition: Callable[[FloatArray], FloatArray],
        box: Box,
        starts: FloatArray,
        rng: np.random.Generator,
        *,
        optimizer_token: int,
    ) -> FloatArray:
        """Record ``optimizer_token`` and return the starts unchanged."""
        calls.append(("optimizer", optimizer_token))
        return starts.copy()

    train_bayesian_uncertainty(
        response,
        UNIT_BOX,
        iterations=1,
        number_initial_evaluations=2,
        model_factory=model_factory,
        model_options={"model_token": 31},
        batch_size=2,
        initial_sampling_function=sampler,
        initial_sampling_options={"sample_token": 37},
        sampling_function=sampler,
        sampling_options={"sample_token": 41},
        optimizer=optimizer,
        optimizer_options={"optimizer_token": 43},
    )
    train_svm_active(
        response,
        UNIT_BOX,
        0.0,
        1.0,
        iterations=1,
        number_initial_evaluations=2,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=3,
        initial_sampling_function=sampler,
        initial_sampling_options={"sample_token": 47},
        sampling_function=sampler,
        sampling_options={"sample_token": 53},
    )
    find_uncertainty_score(
        response,
        ResponseModel().fit(np.array([[0.0], [0.5], [1.0]]), np.array([[0.0], [0.5], [1.0]])),
        0.0,
        1.0,
        sampling_function=sampler,
        sampling_options={"sample_token": 59},
        number_candidate_samples=5,
        evaluation_batch_size=1,
    )
    assert {
        ("model", 31),
        ("sample", 37),
        ("sample", 41),
        ("optimizer", 43),
        ("sample", 47),
        ("sample", 53),
        ("sample", 59),
    } <= set(calls)
