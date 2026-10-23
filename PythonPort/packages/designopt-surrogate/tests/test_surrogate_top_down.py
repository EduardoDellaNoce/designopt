"""Test top-down active learning, its mapping facade, and its candidate strategies.

A coordinate model predicts each response equal to its design coordinate, so limit and
exploration regions have analytic members. Controlled strategies, samplers, and mappings
expose selected designs, forwarded options, and retained evaluation results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import MappingResult
from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    ActiveLearningSnapshotPolicy,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    ExplorationCandidateStrategy,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    LinearSurrogate,
    Prediction,
    SnapshotMode,
    TopDownActiveLearningResult,
    gaussian_misclassification_acquisition,
    sample_limit_random,
    train_top_down,
    train_top_down_mapping,
)

UNIT_BOX = Box(np.array([0.0]), np.array([1.0]))


class CoordinateSurrogate:
    """Retain observations and predict y = x in every output with unit uncertainty.

    Fit and update retain observations without learning a new prediction function.
    This isolates workflow updates from model-fitting accuracy.
    """

    def __init__(self) -> None:
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> CoordinateSurrogate:
        """Retain the observations without numerical fitting."""
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> CoordinateSurrogate:
        """Append newly evaluated rows to the retained observations."""
        assert self.design_samples is not None and self.measures is not None
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the first coordinate in each output column and unit deviation."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean))


class RecordingMapping:
    """Return performance x and feasibility 1 - x, and retain each evaluation batch."""

    def __init__(self) -> None:
        self.calls: list[FloatArray] = []

    def __call__(self, designs: FloatArray) -> MappingResult:
        samples = np.asarray(designs, dtype=float)
        self.calls.append(samples.copy())
        return MappingResult(samples[:, :1], 1.0 - samples[:, :1], {"designs": samples.tolist()})


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the controlled analytic response y = x for every proposed row."""
    return designs[:, :1]


def forbidden(*args: object, **kwargs: object) -> object:
    """Fail if a collaborator is invoked after a required boundary rejection."""
    raise AssertionError("unexpected collaborator work")


def test_top_down_orchestrates_injected_limit_and_exploration_strategies() -> None:
    """Both injected strategies select controlled boundary and exploration designs."""
    candidates = np.array([[-0.75], [-0.5], [0.5], [0.75]])

    def sampler(design_space: Box, number_candidates: int, rng: np.random.Generator) -> FloatArray:
        return candidates.copy()

    def optimizer(
        acquisition: Callable[[FloatArray], FloatArray],
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        return starts.copy()

    class RegionalSurrogate(GaussianProcessSurrogate):
        """Use formula-based response regions and increasing controlled uncertainty."""

        def predict(self, designs: FloatArray) -> Prediction:  # type: ignore[override]
            """Keep the boundary at half a unit and prefer outer exploration points."""
            return Prediction(designs**2, 0.2 + np.abs(designs))

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Give acquisition queries the same controlled uncertainty."""
            return self.predict(designs)

    result: TopDownActiveLearningResult = train_top_down(
        lambda: RegionalSurrogate(length_scale=0.4, optimize_hyperparameters=False),
        lambda designs: designs**2,
        np.array([[-1.0], [0.0], [1.0]]),
        Box(np.array([-1.0]), np.array([1.0])),
        upper_limits=np.array([0.25]),
        iterations=2,
        limit_strategy=LimitCandidateStrategy(
            sampler=sampler, optimizer=optimizer, number_candidates=4
        ),
        exploration_strategy=ExplorationCandidateStrategy(
            sampler=sampler, optimizer=optimizer, number_candidates=4
        ),
        pure_exploration_cadence=2,
        allow_repeated_evaluations=True,
        rng=np.random.default_rng(8),
    )
    assert [record.mode for record in result.iterations] == [
        CandidateMode.LIMIT,
        CandidateMode.EXPLORATION,
    ]
    # Every iteration samples the limit |x| = 0.5. The exploration round adds |x| = 0.75.
    for record in result.iterations:
        assert set(record.selected_designs[:, 0]) <= {-0.75, -0.5, 0.5, 0.75}
        assert 0.5 in np.abs(record.selected_designs[:, 0])
        assert_allclose(record.selected_measures, record.selected_designs**2, atol=1e-12)
    assert 0.75 in np.abs(result.iterations[1].selected_designs[:, 0])
    retained = np.vstack(
        (
            np.array([[-1.0], [0.0], [1.0]]),
            *(record.selected_designs for record in result.iterations),
        )
    )
    assert_allclose(result.design_samples, retained, atol=1e-12)
    assert_allclose(result.measures, result.design_samples**2, atol=1e-12)


def test_top_down_matches_individual_limit_and_supplemental_exploration_cadence() -> None:
    """Split limits and exploration cover every requested response region."""
    requests: list[CandidateRequest] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        requests.append(request)
        if request.mode is CandidateMode.LIMIT:
            value = 0.75 if request.region_lower is None else 0.25
        elif request.region_lower is None:
            value = 0.9
        elif request.region_upper is None:
            value = 0.1
        else:
            value = 0.5
        return CandidateSelection(np.array([[value]]), np.array([1.0]))

    result = train_top_down(
        CoordinateSurrogate,
        lambda designs: designs.copy(),
        np.array([[0.4]]),
        UNIT_BOX,
        lower_limits=0.2,
        upper_limits=0.8,
        iterations=2,
        limit_strategy=strategy,
        exploration_strategy=strategy,
        individual_limit_cadence=1,
        pure_exploration_cadence=1,
    )
    assert_allclose(
        np.sort(result.iterations[0].selected_designs[:, 0]),
        [0.1, 0.25, 0.5, 0.75, 0.9],
        atol=1e-12,
    )
    assert_allclose(
        result.iterations[0].selected_measures, result.iterations[0].selected_designs, atol=1e-12
    )
    assert result.iterations[1].selected_designs.shape == (0, 1)
    assert result.iterations[1].skipped_repeated_evaluations == 5
    requested_regions = {
        (request.mode, request.region_lower, request.region_upper) for request in requests
    }
    assert {
        (CandidateMode.LIMIT, None, 0.8),
        (CandidateMode.LIMIT, 0.2, None),
        (CandidateMode.EXPLORATION, 0.2, 0.8),
        (CandidateMode.EXPLORATION, None, 0.8),
        (CandidateMode.EXPLORATION, 0.2, None),
    } <= requested_regions
    # Round 2 finds only known designs; it keeps its record and the run continues.
    assert result.stop_reason == "iterations_completed"


def test_top_down_skips_rounds_without_a_scheduled_request() -> None:
    """With limit sampling off and exploration every third round, only rounds 3 and 6 run.

    Rounds 1, 2, 4, 5, and 7 request no proposal. They make no record, so the run
    completes its iterations. Round 6 is the last round that requests proposals, so it
    keeps the final checkpoint.
    """
    designs = iter([0.1, 0.3, 0.6, 0.9])

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next novel design for each of the two exploration requests."""
        return CandidateSelection(np.array([[next(designs)]]))

    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=7,
        individual_limit_cadence=None,
        pure_exploration_cadence=3,
        exploration_strategy=explore,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=10),
    )
    assert [record.iteration for record in result.iterations] == [3, 6]
    assert result.stop_reason == "iterations_completed"
    assert result.completed_rounds == 2
    assert result.evaluated_rows == 5
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == 6


def test_top_down_trains_on_finite_rows_and_records_a_rejected_design() -> None:
    """A mapping that returns +Inf for one new design trains on the other rows.

    The response is 1 + 2x, except +Inf at the rejected design 0.6. The round evaluates
    0.3 and 0.6. The linear model update leaves the rejected row out, so the training
    data hold 0, 1, and 0.3. The round record and the ledger keep the rejected design
    response and drops the row from the fit.
    """

    def measure(designs: FloatArray) -> FloatArray:
        """Return 1 + 2x, or +Inf for the rejected design 0.6."""
        return np.where(np.isclose(designs[:, :1], 0.6), np.inf, 1.0 + 2.0 * designs[:, :1])

    result = train_top_down(
        LinearSurrogate,
        measure,
        np.array([[0.0], [1.0]]),
        UNIT_BOX,
        upper_limits=2.0,
        iterations=1,
        individual_limit_cadence=np.inf,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.3], [0.6]]), np.ones(2)),
    )
    record = result.iterations[0]
    assert_allclose(record.selected_designs, [[0.3], [0.6]], atol=1e-12)
    assert_allclose(record.selected_measures, [[1.6], [np.inf]], atol=1e-12)
    assert_allclose(result.design_samples, [[0.0], [1.0], [0.3]], atol=1e-12)
    assert_allclose(result.measures, [[1.0], [3.0], [1.6]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.0], [1.0], [0.3], [0.6]], atol=1e-12)
    assert (result.evaluated_rows, result.completed_rounds) == (4, 1)


def test_top_down_reports_the_progress_of_each_requesting_round() -> None:
    """Round 1 warns that it schedules no request; round 2 reports its start and end.

    With limit sampling off and exploration every second round, only round 2 requests
    designs. It evaluates the novel design 0.25, so one round completes. Round 1 is
    skipped with a warning.
    """
    messages: list[str] = []

    class Handler(logging.Handler):
        """Keep the formatted message of every record."""

        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    logger = logging.Logger("top-down-progress", level=logging.DEBUG)
    logger.addHandler(Handler())
    train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=2,
        individual_limit_cadence=None,
        pure_exploration_cadence=2,
        exploration_strategy=lambda request: CandidateSelection(np.array([[0.25]])),
        logger=logger,
    )
    assert messages == [
        "No candidate request scheduled. Skipping iteration 1.",
        "Starting iteration 2...",
        "Done with iteration 2!",
        "Completed 1 rounds; iterations_completed",
    ]


def test_top_down_rejects_custom_outside_candidates_before_evaluation() -> None:
    """Invalid extension output cannot reach the costly mapping callback."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="candidate strategy"):
        train_top_down(
            LinearSurrogate,
            forbidden,
            np.empty((0, 1)),
            Box([0], [1]),
            upper_limits=0.5,
            initial_model=model,
            iterations=1,
            limit_strategy=lambda _: CandidateSelection(np.array([[2.0]]), np.array([1.0])),
        )


def test_top_down_rejects_nan_cadence() -> None:
    """NaN cannot silently disable a selection cadence.

    Cadence is the interval between the indicated kinds of training rounds.
    """
    with pytest.raises(ValueError, match="cadence"):
        train_top_down(
            LinearSurrogate,
            lambda x: x,
            np.array([[0.0], [1.0]]),
            Box([0], [1]),
            individual_limit_cadence=np.nan,
        )


def test_top_down_can_skip_repeated_evaluations_and_report_them() -> None:
    """Exact duplicate proposals can be skipped explicitly without evaluator calls."""
    x = np.array([[0.0], [1.0]])
    result = train_top_down(
        LinearSurrogate,
        forbidden,
        x,
        Box([0], [1]),
        upper_limits=0.5,
        initial_model=LinearSurrogate().fit(x, x),
        iterations=1,
        allow_repeated_evaluations=False,
        limit_strategy=lambda _: CandidateSelection(np.array([[1.0]]), np.array([0.0])),
    )
    assert result.iterations[0].skipped_repeated_evaluations == 1
    assert result.iterations[0].selected_designs.size == 0


def test_custom_strategy_sees_latent_acquisition_uncertainty() -> None:
    """A custom strategy that calls request.model.predict receives latent uncertainty.

    The model adds noise variance 0.5**2 - 0.1**2 = 0.24 only to response uncertainty,
    so latent deviation 0.1 identifies the acquisition quantity.
    """

    class LatentAwareModel(CoordinateSurrogate):
        """Predict y = x with latent deviation 0.1 and response deviation 0.5."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the response deviation, which includes observation noise."""
            return Prediction(designs[:, :1], np.full_like(designs[:, :1], 0.5), "response")

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Return the latent deviation, which excludes observation noise."""
            return Prediction(designs[:, :1], np.full_like(designs[:, :1], 0.1), "latent")

    seen: list[tuple[Prediction, FloatArray | None]] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Record the strategy view of the model, then propose one novel design."""
        seen.append(
            (request.model.predict(np.array([[0.25], [0.75]])), request.model.design_samples)
        )
        return CandidateSelection(np.array([[0.5]]), np.ones(1))

    train_top_down(
        LatentAwareModel,
        response,
        np.array([[0.0]]),
        Box([0], [1]),
        upper_limits=1,
        iterations=1,
        individual_limit_cadence=np.inf,
        limit_strategy=strategy,
    )
    prediction, designs = seen[0]
    assert prediction.uncertainty_kind == "latent"
    assert_allclose(prediction.standard_deviation, [[0.1], [0.1]], atol=1e-12)
    assert_allclose(prediction.mean, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(designs, [[0.0]], atol=1e-12)


@pytest.mark.parametrize("strategy_type", [LimitCandidateStrategy, ExplorationCandidateStrategy])
@pytest.mark.parametrize("refine_to_known", [False, True])
def test_builtin_strategy_ranks_novel_rows_before_truncation(
    strategy_type: type[LimitCandidateStrategy] | type[ExplorationCandidateStrategy],
    refine_to_known: bool,
) -> None:
    """Known winners and known refinements cannot hide an available novel design."""
    strategy = strategy_type(
        number_candidates=2,
        sampler=lambda *_: np.array([[0.5], [0.25]]),
        optimizer=(lambda *_: np.array([[0.5]])) if refine_to_known else None,
    )
    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        Box([0], [1]),
        upper_limits=0.5,
        iterations=1,
        limit_strategy=strategy,
        exploration_strategy=strategy,
        pure_exploration_cadence=1 if strategy_type is ExplorationCandidateStrategy else None,
    )
    assert_allclose(result.design_samples, [[0.5], [0.25]], atol=1e-12)
    assert result.evaluated_rows == 2


def test_candidate_pool_duplicates_do_not_hide_another_novel_row() -> None:
    """A two-design selection contains two distinct novel coordinates before evaluation."""
    strategy = LimitCandidateStrategy(
        number_candidates=3,
        number_selected=2,
        sampler=lambda *_: np.array([[0.25], [0.25], [0.75]]),
    )
    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        Box([0], [1]),
        upper_limits=0.5,
        iterations=1,
        limit_strategy=strategy,
    )
    assert_allclose(np.sort(result.design_samples[:, 0]), [0.25, 0.5, 0.75], atol=1e-12)


def test_standalone_candidate_request_keeps_repeat_selection_default() -> None:
    """A standalone request permits repeats, so the known best limit candidate remains."""
    request = CandidateRequest(
        CoordinateSurrogate().fit(np.array([[0.5]]), np.array([[0.5]])),
        Box([0], [1]),
        np.array([-np.inf]),
        np.array([0.5]),
        1,
        CandidateMode.LIMIT,
        np.random.default_rng(1),
        evaluation_ledger=np.array([[0.5]]),
    )
    selection = LimitCandidateStrategy(
        number_candidates=2, sampler=lambda *_: np.array([[0.5], [0.25]])
    )(request)
    assert_allclose(selection.designs, [[0.5]], atol=1e-12)


def test_limit_strategy_selected_output_preserves_named_latent_uncertainty() -> None:
    """A latent-uncertainty margin ranks x = 0.25 above x = 0.75 for the limit 0.5.

    With factor 1, the deviations 1 - x give the margins 0.75 - 0.25 = 0.5 and
    0.25 - 0.25 = 0. The acquisition requires the latent uncertainty name.
    """

    class DecreasingUncertainty(CoordinateSurrogate):
        def predict(self, designs: FloatArray) -> Prediction:
            """Return mean x and latent deviation 1 - x."""
            return Prediction(designs[:, :1], 1.0 - designs[:, :1], "latent")

    strategy = LimitCandidateStrategy(
        number_candidates=2,
        sampler=lambda box, count, rng: np.array([[0.25], [0.75]]),
        acquisition_function=lambda prediction, lower, upper, factor: (
            gaussian_misclassification_acquisition(
                prediction, lower, upper, 1.0, uncertainty_kind="latent"
            )
        ),
    )
    model = DecreasingUncertainty().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    result = strategy(
        CandidateRequest(
            model,
            UNIT_BOX,
            np.array([-np.inf]),
            np.array([0.5]),
            1,
            CandidateMode.LIMIT,
            np.random.default_rng(1),
            measure_index=0,
        )
    )
    assert_allclose(result.designs, [[0.25]], atol=1e-12)


def test_direct_candidate_strategies_request_latent_gp_acquisition_quantity() -> None:
    """Exploration scores equal the latent GP deviations of the candidates."""
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=None,
        noise_standard_deviation=0.5,
        optimize_hyperparameters=False,
        standardize=False,
    ).fit([[0.0], [1.0]], [0.0, 2.0])
    starts = np.array([[0.3], [0.7]])
    request = CandidateRequest(
        model,
        UNIT_BOX,
        np.array([-np.inf]),
        np.array([1.0]),
        1,
        CandidateMode.EXPLORATION,
        np.random.default_rng(1),
    )
    exploration = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: starts, number_candidates=2, save_candidates=True
    )
    selection = exploration(request)
    assert_allclose(
        selection.candidate_acquisition,
        model.predict(starts, uncertainty_kind="latent").standard_deviation[:, 0],
        atol=1e-12,
    )
    limit = LimitCandidateStrategy(
        sampler=lambda box, count, rng: starts,
        number_candidates=2,
        acquisition_function=lambda prediction, lower, upper, factor: (
            gaussian_misclassification_acquisition(
                prediction, lower, upper, factor, uncertainty_kind="latent"
            )
        ),
    )
    assert np.all(request.design_space.classify(limit(request).designs)[0])


def test_point_exploration_selects_the_requested_response_region() -> None:
    """Distance-based exploration selects 0.1 inside [0, 0.4], rather than 0.9."""
    model = LinearSurrogate().fit(np.array([[0.0], [0.2]]), np.array([[0.0], [0.2]]))
    request = CandidateRequest(
        model,
        UNIT_BOX,
        np.array([0.0]),
        np.array([0.4]),
        1,
        CandidateMode.EXPLORATION,
        np.random.default_rng(0),
        0,
        0.0,
        0.4,
    )
    strategy = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: np.array([[0.1], [0.9]]), number_candidates=2
    )
    assert_allclose(strategy(request).designs, [[0.1]], atol=1e-12)


def test_point_model_exploration_selects_analytic_maximin_design_from_large_pools() -> None:
    """Point-model exploration selects the analytic maximum nearest-observation distance.

    All retained observations lie at the origin in a unit box.
    Candidate distance therefore equals its first coordinate and reaches one at [1, 0].
    """

    class PointSurrogate(CoordinateSurrogate):
        def predict(self, designs: FloatArray) -> Prediction:
            return Prediction(super().predict(designs).mean, None)

    candidate_count = 1_100
    candidates = np.column_stack(
        (np.linspace(0.0, 1.0, candidate_count), np.zeros(candidate_count))
    )
    training = np.zeros((1_200, 2))
    strategy = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: candidates.copy(), number_candidates=candidate_count
    )
    selection = strategy(
        CandidateRequest(
            PointSurrogate().fit(training, training[:, :1]),
            Box(np.zeros(2), np.ones(2)),
            np.array([-np.inf]),
            np.array([np.inf]),
            1,
            CandidateMode.EXPLORATION,
            np.random.default_rng(1),
        )
    )
    assert_allclose(selection.designs, [[1.0, 0.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(selection.acquisition, [1.0])


@pytest.mark.parametrize("refined", [0.25, 0.9])
def test_exploration_prefers_regional_members_across_sampled_and_refined_pools(
    refined: float,
) -> None:
    """A separate optimizer batch cannot trigger fallback when a novel regional member exists."""

    class IncreasingUncertainty(CoordinateSurrogate):
        """Give larger coordinates greater uncertainty while keeping mean y = x."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the analytic response and deviation x."""
            return Prediction(designs[:, :1], designs[:, :1])

    candidates = np.array([[0.25], [0.75]]) if refined > 0.5 else np.array([[0.6], [0.75]])
    selection = ExplorationCandidateStrategy(
        number_candidates=2,
        sampler=lambda *_: candidates,
        optimizer=lambda *_: np.array([[refined]]),
    )(
        CandidateRequest(
            IncreasingUncertainty().fit(np.array([[0.5]]), np.array([[0.5]])),
            Box([0], [1]),
            np.array([0.0]),
            np.array([0.5]),
            1,
            CandidateMode.EXPLORATION,
            np.random.default_rng(1),
            measure_index=0,
            region_lower=0.0,
            region_upper=0.5,
            evaluation_ledger=np.array([[0.5]]),
            allow_repeated_evaluations=False,
        )
    )
    assert_allclose(selection.designs, [[0.25]], atol=1e-12)
    assert np.all(selection.is_in_requested_region)
    assert not selection.used_region_fallback


@pytest.mark.parametrize("count", [1, 3])
def test_top_down_initializer_requires_requested_rows(count: int) -> None:
    """Too few and too many initial rows fail before expensive evaluation."""
    with pytest.raises(ValueError, match="sampling"):
        train_top_down_mapping(
            forbidden,
            [0.0],
            [1.0],
            iterations=0,
            number_initial_evaluations=2,
            initial_sampling_function=lambda box, requested, rng: np.zeros((count, 1)),
        )


@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_top_down_iterations_are_rejected_before_initial_sampling(value: object) -> None:
    """The mapping facade rejects an invalid iteration count before sampling or evaluation.

    Each value checks one rule: a Boolean is not a count, a count must be an integer,
    and a count cannot be negative.
    """
    with pytest.raises(ValueError, match="iterations"):
        train_top_down_mapping(
            forbidden,
            np.array([0]),
            np.array([1]),
            iterations=value,  # type: ignore[arg-type]
            initial_sampling_function=forbidden,
            logging_level=None,
        )


def test_point_mapping_retains_default_count_and_paired_initial_evidence() -> None:
    """Effective controls expose the default pool and only actually evaluated rows.

    One design variable gives min(1_000_000, floor(53_687_091 / 11)) = 1_000_000.
    """
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=3,
        iterations=0,
        initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.25], [0.75]]),
        logging_level="off",
    )
    assert result.effective_options.candidate_count == 1_000_000
    assert_allclose(result.initial_designs, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(result.initial_performance, [[0.25], [0.75]], atol=1e-12)


def test_point_mapping_route_option_overrides_the_point_candidate_count() -> None:
    """A sampler setting in the route options takes precedence over point_candidate_count."""
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=2,
        iterations=0,
        point_candidate_count=5,
        sampling_limits_options={"acquisition_parameters": {"NumberOfCandidates": 7}},
        logging_level="off",
    )
    assert result.effective_options.candidate_count == 7


@pytest.mark.parametrize(
    "mapping,designs,performance,feasibility_columns",
    [
        pytest.param(
            lambda designs: (designs[:, :1], []),
            [[0.25], [0.75]],
            [[0.25], [0.75]],
            0,
            id="empty-output-group",
        ),
        pytest.param(
            lambda designs: (np.array([designs[0, 0], 1.0 - designs[0, 0]]), None),
            [[0.25]],
            [[0.25, 0.75]],
            None,
            id="vector-for-one-design",
        ),
    ],
)
def test_top_down_mapping_reads_output_groups_by_design_row(
    mapping: Callable[[FloatArray], object],
    designs: list[list[float]],
    performance: list[list[float]],
    feasibility_columns: int | None,
) -> None:
    """An empty group has zero columns, and a vector for one design is one row."""
    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.2,
        0.8,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=len(designs),
        iterations=0,
        initial_sampling_function=lambda box, count, rng: np.array(designs),
        logging_level="off",
        rng=np.random.default_rng(0),
    )
    assert result.initial_performance is not None
    assert_allclose(result.initial_performance, performance, atol=1e-12)
    if feasibility_columns is not None:
        assert result.initial_physical_feasibility is not None
        assert result.initial_physical_feasibility.shape == (len(designs), feasibility_columns)


def test_top_down_mapping_facade_initializes_forwards_options_and_traces_mapping() -> None:
    """The mapping workflow initializes observations and forwards callback options."""
    mapping = RecordingMapping()
    model_options_seen: list[Mapping[str, object]] = []
    sampler_options_seen: list[Mapping[str, object]] = []
    initial_requests: list[tuple[int, int, FloatArray]] = []
    limit_requests: list[tuple[int, object, object]] = []

    def model_factory(**options: object) -> CoordinateSurrogate:
        model_options_seen.append(options)
        return CoordinateSurrogate()

    def initial_sampler(
        box: Box, count: int, rng: np.random.Generator, *, marker: int
    ) -> FloatArray:
        initial_requests.append((marker, count, box.as_array()))
        return np.full((count, 1), 0.4)

    def limit_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
        common_token: int,
        limit_token: int,
    ) -> FloatArray:
        limit_requests.append((measure_index, lower_limit, upper_limit))
        sampler_options_seen.append({"common_token": common_token, "limit_token": limit_token})
        return np.array([[0.5]])

    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.2,
        0.8,
        model_type="point-prediction",
        model_factory=model_factory,
        model_options={"constructor_token": 9},
        new_model_initial_region=np.array([[0.4], [0.4]]),
        new_model_initial_region_growth=0,
        number_initial_evaluations=4,
        measure_choice="physical-feasibility",
        iterations=1,
        individual_limit_cadence=2,
        point_candidate_count=5,
        initial_sampling_function=initial_sampler,
        initial_sampling_options={"marker": 3},
        sampling_limits_function=limit_sampler,
        sampling_common_options={"common_token": 7},
        sampling_limits_options={"limit_token": 11},
        logging_level="off",
        rng=np.random.default_rng(6),
    )
    for marker, count, box in initial_requests:
        assert (marker, count) == (3, 4)
        assert_allclose(box, [[0.4], [0.4]], rtol=1e-12, atol=1e-12)
    assert initial_requests
    assert limit_requests
    # The point count binds only to the random samplers, so the custom sampler gets none.
    assert all(request == (0, 0.2, 0.8) for request in limit_requests)
    assert {"constructor_token": 9} in model_options_seen
    assert {"common_token": 7, "limit_token": 11} in sampler_options_seen
    assert_allclose(result.initial_designs, [[0.4]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.initial_performance, [[0.4]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.initial_physical_feasibility, [[0.6]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.measures, [[0.6], [0.5]])
    assert result.measure_choice == "physical-feasibility"
    assert result.model_type == "point-prediction"
    assert result.iterations[0].mapping_metadata == {"designs": [[0.5]]}
    assert_allclose(result.iterations[0].performance, [[0.5]], rtol=1e-12, atol=1e-12)


def test_point_prediction_route_with_its_default_model_fits_the_limit_contour() -> None:
    """The response x**2 + y**2 equals the upper limit 0.5 on the circle of radius sqrt(0.5).

    The route uses its default model, a cascade-forward network with 10 hidden units, and
    its default 10 initial designs and 30 rounds. The test pins 1000 candidates per route,
    the pool with which the tolerance was calibrated, so it stays fast; the default
    pool of one million candidates resolves the boundary more finely but costs more. With
    these settings, the contour error of seeds 0 to 5 stays below 0.04 at both the minimum
    and the locked dependency versions. A smaller network or fewer rounds missed the
    tolerance for some seeds at the minimum versions. The tolerance is 10% of the limit band
    width.
    """

    def circle_response(designs: FloatArray) -> FloatArray:
        return (designs[:, 0] ** 2 + designs[:, 1] ** 2)[:, None]

    result = train_top_down_mapping(
        circle_response,
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        0.0,
        0.5,
        model_type="point-prediction",
        point_candidate_count=1000,
        logging_level="off",
        rng=np.random.default_rng(0),
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    circle = np.sqrt(0.5) * np.column_stack((np.cos(angles), np.sin(angles)))
    assert result.stop_reason == "iterations_completed"
    assert_allclose(result.model.predict(circle).mean, 0.5, atol=0.05)


def test_top_down_mapping_resumes_an_initial_model_without_evaluation() -> None:
    """A fitted initial model bypasses initial sampling and evaluation."""
    mapping = RecordingMapping()
    resumed = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.2,
        0.8,
        model_type="point-prediction",
        initial_model=CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
        iterations=0,
        logging_level="off",
    )
    assert_allclose(resumed.model.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(resumed.model.measures, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(resumed.model.predict([[0.25], [0.75]]).mean, [[0.25], [0.75]], atol=1e-12)
    assert mapping.calls == []
    assert resumed.initial_designs.shape == (0, 1)


@pytest.mark.parametrize("keyword", ["rng", "evaluation_ledger"])
def test_top_down_mapping_rejects_sampling_options_that_repeat_workflow_keywords(
    keyword: str,
) -> None:
    """A sampling option cannot silently replace a value that the workflow passes."""
    with pytest.raises(TypeError, match=keyword):
        train_top_down_mapping(
            RecordingMapping(),
            np.array([0.0]),
            np.array([1.0]),
            0.0,
            1.0,
            model_type="point-prediction",
            model_factory=CoordinateSurrogate,
            new_model_initial_region=np.array([[0.4], [0.4]]),
            new_model_initial_region_growth=0,
            number_initial_evaluations=1,
            iterations=1,
            sampling_common_options={keyword: None},
            logging_level="off",
        )


def test_top_down_mapping_records_an_empty_sampling_round() -> None:
    """A sampler that proposes no designs leaves only the initial evaluation."""
    mapping = RecordingMapping()
    empty = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.0,
        1.0,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        new_model_initial_region=np.array([[0.4], [0.4]]),
        new_model_initial_region_growth=0,
        number_initial_evaluations=1,
        iterations=1,
        sampling_limits_function=lambda *args, **kwargs: np.empty((0, 1)),
        logging_level="off",
    )
    assert_allclose(np.concatenate(mapping.calls), [[0.4]], atol=1e-12)
    assert_allclose(empty.design_samples, [[0.4]], atol=1e-12)
    assert_allclose(empty.measures, [[0.4]], atol=1e-12)
    assert empty.iterations[0].selected_designs.shape == (0, 1)


def test_top_down_mapping_deduplicates_all_sampling_batches() -> None:
    """Repeated regional proposals retain one evaluation per distinct design."""
    mapping = RecordingMapping()

    def limit_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
    ) -> FloatArray:
        if lower_limit is None:
            return np.array([[0.75], [0.5], [0.75]])
        return np.array([[0.25], [0.5]])

    def exploration_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: object,
        upper_limit: object,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
    ) -> FloatArray:
        if lower_limit is None:
            return np.array([[0.9], [0.6]])
        if upper_limit is None:
            return np.array([[0.1], [0.6]])
        return np.array([[0.5], [0.6]])

    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.2,
        0.8,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        new_model_initial_region=np.array([[0.4], [0.4]]),
        new_model_initial_region_growth=0,
        number_initial_evaluations=1,
        iterations=1,
        individual_limit_cadence=1,
        pure_exploration_cadence=1,
        sampling_limits_function=limit_sampler,
        sampling_exploration_function=exploration_sampler,
        logging_level="off",
    )
    record = result.iterations[0]
    assert_allclose(
        np.sort(record.selected_designs[:, 0]), [0.1, 0.25, 0.5, 0.6, 0.75, 0.9], atol=1e-12
    )
    assert_allclose(
        np.sort(np.concatenate(mapping.calls)[:, 0]),
        [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9],
        atol=1e-12,
    )
    assert_allclose(record.selected_measures, record.selected_designs, atol=1e-12)
    assert_allclose(record.performance, record.selected_designs, atol=1e-12)
    assert_allclose(record.physical_feasibility, 1.0 - record.selected_designs, atol=1e-12)


def test_top_down_mapping_records_regional_fallback_without_acquisition() -> None:
    """An unreachable exploration region records its fallback and no acquisition value.

    The coordinate model predicts y = x. The training designs 0.2 and 0.6, grown by 0.1 of
    the unit width, bound the candidate pool to [0.1, 0.7]. The interval [0, 1] holds every
    candidate. No candidate predicts y > 1 or y < 0, so both exterior requests fall back to
    the candidate nearest their region. The random sampler ranks by distance and computes
    no acquisition value, so the round stores NaN for every evaluated design.
    """
    result = train_top_down_mapping(
        RecordingMapping(),
        np.array([0.0]),
        np.array([1.0]),
        0.0,
        1.0,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=2,
        iterations=1,
        individual_limit_cadence=None,
        pure_exploration_cadence=1,
        point_candidate_count=20,
        initial_sampling_function=lambda box, count, rng: np.array([[0.2], [0.6]]),
        logging_level="off",
        rng=np.random.default_rng(0),
    )
    record = result.iterations[0]
    interval, above, below = record.candidate_selections
    assert interval.used_region_fallback is False
    assert_array_equal(interval.is_in_requested_region, [True])
    for exterior in (above, below):
        assert exterior.used_region_fallback is True
        assert_array_equal(exterior.is_in_requested_region, [False])
        assert exterior.acquisition is None
    assert record.acquisition.shape == (3,)
    assert np.all(np.isnan(record.acquisition))


def test_top_down_mapping_passes_the_ledger_to_a_wrapped_maintained_sampler() -> None:
    """A partial-wrapped random limit sampler still removes the known design 0.4.

    The pool holds the known design 0.4 and the novel design 0.6. For the limits [0, 0.45],
    their boundary distances divided by the span 0.45 are 0.11 and 0.33. Neither meets the
    maximum cutoff 0.1, so the sampler keeps the candidate nearest the boundary. Without
    the evaluation ledger that is the known design, and the round would evaluate nothing.
    With the ledger the sampler removes 0.4 first and selects 0.6.
    """
    mapping = RecordingMapping()
    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.0,
        0.45,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=1,
        iterations=2,
        individual_limit_cadence=np.inf,
        initial_sampling_function=lambda box, count, rng: np.array([[0.4]]),
        sampling_limits_function=functools.partial(
            sample_limit_random,
            acquisition_parameters=2,
            sampling_function=lambda box, count, rng: np.array([[0.4], [0.6]]),
            region_growth_rate=1.0,
        ),
        logging_level="off",
    )
    assert_allclose(result.iterations[0].selected_designs, [[0.6]], atol=1e-12)
    assert_allclose(np.concatenate(mapping.calls), [[0.4], [0.6]], atol=1e-12)
