"""Test shared active-learning rules for evaluation eligibility, budgets, and traces.

The top-down, Bayesian, basic, and classifier trainers share these rules.
An evaluation ledger holds known design coordinates without responses. Controlled
evaluators expose which designs receive physical observations. Formula predictors
isolate selection from fitting.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import MappingResult
from designopt.core.arrays import BoolArray, FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    BayesianUncertaintyResult,
    CandidateRequest,
    CandidateSelection,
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
from designopt.surrogate.active_learning import BayesianUncertaintyIteration
from designopt.surrogate.top_down import TopDownIteration

UNIT_BOX = Box([0.0], [1.0])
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


@dataclass
class BoundaryClassifier:
    """Retain labels and predict the analytic decision score x - 0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return finite decision scores and their predicted binary labels."""
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


def fit_boundary_classifier(
    designs: FloatArray, labels: BoolArray, two_options: object, one_options: object
) -> BoundaryClassifier:
    """Retain the supplied observations as the controlled classifier."""
    return BoundaryClassifier(designs.copy(), labels.copy())


@dataclass
class FormulaSurrogate:
    """Retain observations and predict the analytic response 1 + 2x with latent uncertainty."""

    design_samples: FloatArray | None = None
    measures: FloatArray | None = None
    drop_old_rows: bool = False

    def fit(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Retain supplied observations without numerical fitting."""
        self.design_samples = designs.copy()
        self.measures = measures.copy()
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Optionally retain only the latest rows to separate the ledger from the fit data."""
        if self.drop_old_rows:
            return FormulaSurrogate(drop_old_rows=True).fit(designs, measures)
        assert self.design_samples is not None and self.measures is not None
        return FormulaSurrogate().fit(
            np.vstack((self.design_samples, designs)), np.vstack((self.measures, measures))
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return finite affine means and unit latent uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(1 + 2 * designs[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean), uncertainty_kind="latent")


class ObservedMapping:
    """Evaluate the analytic response 1 + 2x and retain physically observed designs."""

    def __init__(self) -> None:
        self.observed: list[FloatArray] = []

    def __call__(self, designs: FloatArray) -> MappingResult:
        """Record actual design rows and return one plus twice the first coordinate."""
        self.observed.append(designs.copy())
        return MappingResult(1 + 2 * designs[:, :1], None)

    def measure(self, designs: FloatArray) -> FloatArray:
        """Provide the same physical response for the scalar-measure interface."""
        result = self(designs).performance
        assert result is not None
        return result


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the controlled analytic response y = x for every proposed row."""
    return designs[:, :1]


def recording_response(evaluated: list[FloatArray]) -> Callable[[FloatArray], FloatArray]:
    """Return the response y = x that appends each evaluated batch to the given list."""

    def measure(designs: FloatArray) -> FloatArray:
        evaluated.append(designs.copy())
        return designs[:, :1]

    return measure


def forbidden(*args: object, **kwargs: object) -> object:
    """Fail if physical evaluation runs after a required boundary rejection."""
    raise AssertionError("unexpected physical evaluation")


def endpoints_and_midpoint(
    box: Box, count: int, rng: np.random.Generator, **options: object
) -> FloatArray:
    """Propose both known endpoints and one novel midpoint."""
    return np.array([[0.0], [0.5], [1.0]])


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


def run_workflow(
    workflow: str,
    mapping: ObservedMapping,
    initial_designs: FloatArray,
    **options: object,
) -> Result:
    """Run one regression workflow from three proposed initial designs on [0, 1].

    The limits are [0, 4]. The basic trainer evaluates ``initial_designs`` directly.
    The other trainers propose the endpoints and the midpoint.
    """
    if workflow == "topdown":
        return train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0,
            4,
            model_type="point-prediction",
            model_factory=lambda **kwargs: FormulaSurrogate(),
            number_initial_evaluations=3,
            initial_sampling_function=endpoints_and_midpoint,
            logging_level="off",
            **options,
        )
    if workflow == "bayesian":
        return train_bayesian_uncertainty(
            mapping,
            Box([0], [1]),
            model_factory=lambda **kwargs: FormulaSurrogate(),
            number_initial_evaluations=3,
            initial_sampling_function=endpoints_and_midpoint,
            logging_level="off",
            **options,
        )
    return train_active(
        FormulaSurrogate,
        mapping.measure,
        initial_designs,
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([0]),
        upper_limits=np.array([4]),
        **options,
    )


@pytest.mark.parametrize("workflow", ["topdown", "bayesian", "active"])
def test_initial_known_endpoints_do_not_receive_physical_evaluations(workflow: str) -> None:
    """Only the midpoint is evaluated; its analytic response is 1 + 2 * 0.5 = 2."""
    mapping = ObservedMapping()
    result = run_workflow(
        workflow,
        mapping,
        np.array([[0.0], [0.5], [1.0]]),
        initial_evaluation_ledger=np.array([[0.0], [1.0]]),
        iterations=0,
    )
    assert_allclose(np.vstack(mapping.observed), [[0.5]], atol=1e-12)
    assert_allclose(result.measures, [[2.0]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.0], [1.0], [0.5]], atol=1e-12)
    assert result.evaluated_rows == 1
    assert result.elapsed_seconds is not None and result.elapsed_seconds >= 0.0


@pytest.mark.parametrize("workflow", ["topdown", "bayesian", "active"])
def test_exhausted_initial_ledger_returns_unavailable_model(workflow: str) -> None:
    """Known coordinates provide no response values and cannot fit a new model."""
    mapping = ObservedMapping()
    known = np.array([[0.0], [0.5], [1.0]])
    result = run_workflow(workflow, mapping, known, initial_evaluation_ledger=known, iterations=4)
    assert result.model is None
    assert result.stop_reason == "no_novel_designs"
    assert not mapping.observed
    assert result.design_samples.shape[0] == 0
    assert result.measures.shape[0] == 0
    assert result.evaluated_rows == 0
    assert result.model_fits == 0


@pytest.mark.parametrize("workflow", ["topdown", "bayesian", "active"])
def test_regression_workflows_reject_an_invalid_initial_evaluation_ledger(workflow: str) -> None:
    """A nonfinite ledger coordinate fails before any physical evaluation."""
    mapping = ObservedMapping()
    with pytest.raises(ValueError, match="initial_evaluation_ledger"):
        run_workflow(
            workflow,
            mapping,
            np.array([[0.5]]),
            initial_evaluation_ledger=np.array([[np.inf]]),
            iterations=0,
        )
    assert not mapping.observed


@pytest.mark.parametrize("workflow", ["topdown", "bayesian"])
def test_regression_workflows_reject_infinite_physical_truth(workflow: str) -> None:
    """Signed infinities can label classifier truth, but they cannot train a regression model."""

    def signed_signals(designs: FloatArray) -> FloatArray:
        return np.where(designs[:, :1] < 0.5, -np.inf, np.inf)

    two_designs = {
        "number_initial_evaluations": 2,
        "iterations": 0,
        "initial_sampling_function": lambda box, count, rng: np.array([[0.25], [0.75]]),
        "logging_level": "off",
    }
    with pytest.raises(ValueError, match="performance"):
        if workflow == "topdown":
            train_top_down_mapping(
                signed_signals,
                [0.0],
                [1.0],
                model_factory=lambda **kwargs: FormulaSurrogate(),
                **two_designs,  # type: ignore[arg-type]
            )
        else:
            train_bayesian_uncertainty(
                signed_signals,
                UNIT_BOX,
                model_factory=lambda **kwargs: FormulaSurrogate(),
                **two_designs,  # type: ignore[arg-type]
            )


def test_top_down_preserves_repeated_observations_selected_in_one_batch() -> None:
    """Repeat-enabled updates evaluate both explicitly selected midpoint observations."""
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
    """Three known proposals and one remaining evaluation give one repeated evaluation.

    Initialization evaluates the three designs, which leaves one of four evaluations.
    The strategy proposes the same three designs again. The budget truncates the batch
    to one row, so only one known design is evaluated again.
    """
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
    record = result.iterations[0]
    assert_allclose(record.selected_designs, [[0.25]], atol=1e-12)
    assert record.repeated_evaluations == 1


def test_bayesian_ledger_remembers_rows_discarded_by_model_updates() -> None:
    """An initial endpoint remains known after the predictor retains only a midpoint."""
    mapping = ObservedMapping()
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
        logging_level="off",
    )
    assert_allclose(np.vstack(mapping.observed), [[0], [1], [0.5]], atol=1e-12)
    assert result.stop_reason == "no_novel_designs"
    assert_allclose(result.evaluation_ledger, [[0], [1], [0.5]], atol=1e-12)


@pytest.mark.parametrize("workflow", ["topdown", "topdown_mapping", "bayesian"])
@pytest.mark.parametrize("iterations", [0, 1])
def test_narrowed_proposal_box_retains_broader_observations(workflow: str, iterations: int) -> None:
    """Resume broader fitted data and evaluate only a novel in-box design.

    Old coordinates retain valid response evidence after proposal bounds narrow.
    The evaluation ledger suppresses a known in-box design absent from the fit.
    Zero iterations check passive resume. One iteration checks bounded new evaluation.
    """
    mapping = ObservedMapping()
    model = FormulaSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    box = Box([0.25], [0.75])
    common: dict[str, object] = {
        "initial_model": model,
        "initial_evaluation_ledger": np.array([[-1.0], [0.5], [2.0]]),
        "iterations": iterations,
    }

    def select(request: CandidateRequest) -> CandidateSelection:
        """Return known and novel bounded designs for eligibility filtering."""
        return CandidateSelection(np.array([[0.5], [0.6]]), np.array([2.0, 1.0]))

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
            logging_level="off",
            **common,  # type: ignore[arg-type]
        )
    else:
        result = train_bayesian_uncertainty(
            mapping,
            box,
            batch_size=2,
            sampling_function=lambda box, count, rng: np.array([[0.5], [0.6]]),
            optimizer=keep_starts,
            logging_level="off",
            **common,  # type: ignore[arg-type]
        )
    expected_designs = [[0.0], [1.0]] if iterations == 0 else [[0.0], [1.0], [0.6]]
    expected_ledger = [-1.0, 0.0, 0.5, 1.0, 2.0]
    if iterations:
        expected_ledger.insert(3, 0.6)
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
    """Reject an exterior proposal before evaluation despite valid broad history.

    Historical responses remain usable. New observations must respect proposal bounds.
    """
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
                logging_level="off",
            )
    assert not mapping.observed


@pytest.mark.parametrize("route", ["top", "mapping", "bayesian"])
def test_expensive_evaluation_budget_caps_initialization_at_three(route: str) -> None:
    """Initialization and later rounds together never evaluate a fourth row."""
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
            logging_level="off",
        )
    else:
        result = train_bayesian_uncertainty(
            measure,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            iterations=3,
            max_evaluations=3,
            logging_level="off",
        )
    assert sum(batch.shape[0] for batch in evaluated) == 3
    assert result.evaluated_rows == 3
    assert result.stop_reason == "evaluation_budget"


@pytest.mark.parametrize("repeat", [False, True])
def test_bayesian_resume_charges_only_actual_new_or_opted_in_noisy_rows(repeat: bool) -> None:
    """Resume data is uncharged and default repeated proposals consume no work."""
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
        logging_level="off",
    )
    assert sum(batch.shape[0] for batch in evaluated) == (3 if repeat else 0)
    assert result.evaluated_rows == (3 if repeat else 0)
    assert result.stop_reason == ("evaluation_budget" if repeat else "no_novel_designs")


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("route", ["bayesian", "mapping", "svm"])
def test_noisy_initialization_explicitly_preserves_repeated_observations(
    route: str, repeat: bool
) -> None:
    """Only explicit noisy-repeat initialization evaluates all three identical rows."""
    evaluated: list[FloatArray] = []
    measure = recording_response(evaluated)
    common: dict[str, object] = dict(
        iterations=0,
        number_initial_evaluations=3,
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        allow_repeated_evaluations=repeat,
        max_evaluations=3,
        logging_level="off",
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
            classifier_trainer=fit_boundary_classifier,
            **common,  # type: ignore[arg-type]
        )
    expected = 3 if repeat else 1
    assert result.evaluated_rows == expected
    assert sum(rows.shape[0] for rows in evaluated) == expected


def test_basic_learning_fit_budget_stops_before_a_new_expensive_round() -> None:
    """One allowed initial fit leaves the configured rounds unstarted."""
    evaluated: list[FloatArray] = []
    result = train_active(
        LinearSurrogate,
        recording_response(evaluated),
        np.array([[0.0], [1.0]]),
        lower_bounds=np.array([0.0]),
        upper_bounds=np.array([1.0]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([0.5]),
        iterations=3,
        maximum_model_fits=1,
    )
    assert result.model_fits == 1
    assert result.stop_reason == "fit_budget"
    assert sum(rows.shape[0] for rows in evaluated) == 2


def test_basic_learning_retries_known_pools_within_the_allowance() -> None:
    """The second proposal can supply a novel row without fitting an empty first round."""
    pools = iter([np.array([[0.0]]), np.array([[0.25]])])
    result = train_active(
        ResponseModel,
        response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=2,
        candidate_count=1,
        sampling_function=lambda *_: next(pools),
        maximum_no_progress_rounds=2,
    )
    assert_allclose(result.design_samples, [[0.0], [0.25]], atol=1e-12)
    assert result.proposal_rounds == 2
    assert result.model_fits == 2
    assert result.completed_rounds == 1


def test_basic_no_progress_allowance_stops_an_all_known_sampler() -> None:
    """Rejected pools consume proposals but no new evaluations or accepted-design trace."""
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
        maximum_no_progress_rounds=2,
    )
    assert result.stop_reason == "no_novel_designs"
    assert result.proposal_rounds == 2
    assert result.evaluated_rows == 1
    assert result.completed_rounds == 0


@pytest.mark.parametrize("route", ["top_down", "bayesian", "svm"])
def test_empty_last_round_reports_no_novel_designs_and_completes_no_round(route: str) -> None:
    """A last round that finds only the known design 0.5 stops with no_novel_designs.

    Every trainer applies the no-progress allowance of one in its last round too. The
    round keeps its record, but it evaluated nothing and did not update the model, so it
    is not a completed round.
    """
    known = np.array([[0.5]])
    result: Result
    if route == "top_down":
        result = train_top_down(
            ResponseModel,
            forbidden,
            np.empty((0, 1)),
            UNIT_BOX,
            initial_model=ResponseModel().fit(known, known),
            upper_limits=1.0,
            iterations=1,
            individual_limit_cadence=np.inf,
            limit_strategy=lambda request: CandidateSelection(known),
            logging_level=None,
        )
    elif route == "bayesian":
        result = train_bayesian_uncertainty(
            forbidden,
            UNIT_BOX,
            initial_model=ResponseModel().fit(known, known),
            iterations=1,
            batch_size=1,
            sampling_function=lambda box, count, rng: known.copy(),
            optimizer=keep_starts,
            logging_level=None,
        )
    else:
        result = train_svm_active(
            forbidden,
            UNIT_BOX,
            initial_model=BoundaryClassifier(known, np.array([True])),
            classifier_trainer=fit_boundary_classifier,
            iterations=1,
            candidate_count=1,
            duplicate_retry_multiplier=1,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
            logging_level=None,
        )
    assert result.stop_reason is LearningStopReason.NO_NOVEL_DESIGNS
    assert result.stop_reason == "no_novel_designs"
    assert result.completed_rounds == 0
    assert result.evaluated_rows == 0
    assert len(result.iterations) == 1
    assert result.elapsed_seconds is not None and result.elapsed_seconds >= 0.0


@pytest.mark.parametrize(
    ("route", "value"), [("top_down", None), ("bayesian", 0), ("svm", True), ("basic", 1.5)]
)
def test_no_progress_control_requires_a_positive_integer(route: str, value: object) -> None:
    """Every trainer rejects an allowance that is not a positive non-Boolean integer.

    None, the optional-budget convention, is also invalid: the allowance is required.
    Each trainer checks one invalid value; all trainers share the same check.
    """
    with pytest.raises(ValueError, match="maximum_no_progress_rounds"):
        if route == "top_down":
            train_top_down(
                ResponseModel,
                response,
                np.array([[0.0]]),
                Box([0], [1]),
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
            )
        elif route == "bayesian":
            train_bayesian_uncertainty(
                response,
                Box([0], [1]),
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
                logging_level=None,
            )
        elif route == "svm":
            train_svm_active(
                response,
                Box([0], [1]),
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
                logging_level=None,
            )
        else:
            train_active(
                ResponseModel,
                forbidden,
                np.array([[0.0]]),
                lower_bounds=np.array([0]),
                upper_bounds=np.array([1]),
                lower_limits=np.array([-np.inf]),
                upper_limits=np.array([1]),
                iterations=1,
                maximum_no_progress_rounds=value,  # type: ignore[arg-type]
            )


def test_retain_trace_control_requires_a_bool() -> None:
    """Only an exact bool selects whether completed records are stored; 1 is rejected."""
    with pytest.raises(TypeError, match="retain_trace"):
        train_top_down(
            ResponseModel,
            response,
            np.array([[0.0]]),
            Box([0], [1]),
            retain_trace=1,  # type: ignore[arg-type]
        )


def test_mapping_streaming_emits_complete_channels_without_retaining_records() -> None:
    """A streamed record keeps every mapping output while the result keeps no record list.

    The physical feasibility group has 1000 columns of 2x, so x = 0.75 gives 1.5.
    """
    records: list[TopDownIteration] = []

    def mapping(designs: FloatArray) -> tuple[FloatArray, FloatArray, dict[str, str]]:
        """Return performance x, a wide feasibility group, and metadata."""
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
        logging_level=None,
    )
    assert result.iterations == ()
    assert result.completed_rounds == 1
    assert result.final_checkpoint is None
    assert_allclose(records[0].performance, [[0.75]], atol=1e-12)
    assert_allclose(records[0].physical_feasibility, np.full((1, 1_000), 1.5), atol=1e-12)
    assert records[0].mapping_metadata["sensor"] == "controlled"


def test_streamed_learning_matches_retained_learning_outcomes() -> None:
    """No-retained-trace mode preserves selected designs and completed work."""
    streamed: list[BayesianUncertaintyIteration] = []

    def run(retain_trace: bool, sink: Callable | None = None) -> BayesianUncertaintyResult:
        """Run the same formula-based candidate problem with either evidence mode."""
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
            logging_level="off",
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
        calls.append(("model", model_token))
        return ResponseModel()

    def sampler(box: Box, count: int, rng: np.random.Generator, *, sample_token: int) -> FloatArray:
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
