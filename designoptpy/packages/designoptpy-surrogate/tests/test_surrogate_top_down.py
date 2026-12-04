# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test top-down active learning, its mapping facade, and its candidate strategies."""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Mapping
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core import MappingResult
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    ActiveLearningSnapshotPolicy,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    ExplorationCandidateStrategy,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    LinearSurrogate,
    PolynomialSurrogate,
    Prediction,
    SnapshotMode,
    TopDownActiveLearningResult,
    gaussian_straddle_acquisition,
    sample_limit_random,
    select_prediction,
    train_top_down,
    train_top_down_mapping,
)
from designoptpy.surrogate.model_protocols import MeasureSelection

UNIT_BOX = Box(np.array([0.0]), np.array([1.0]))


class CoordinateSurrogate:
    """Predict y = x with unit deviation, so workflow tests do not depend on fit accuracy."""

    def __init__(self) -> None:
        """Start without retained observations."""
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
        """Return the first coordinate in each output column with unit deviation."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean))


class RecordingMapping:
    """Return performance x and feasibility 1 - x, and retain each evaluation batch."""

    def __init__(self) -> None:
        """Start with no recorded evaluation batches."""
        self.calls: list[FloatArray] = []

    def __call__(self, designs: FloatArray) -> MappingResult:
        """Record the designs; return performance x, feasibility 1 - x, and design metadata."""
        samples = np.asarray(designs, dtype=float)
        self.calls.append(samples.copy())
        return MappingResult(samples[:, :1], 1.0 - samples[:, :1], {"designs": samples.tolist()})


def response(designs: FloatArray) -> FloatArray:
    """Return the analytic response y = x for every design row."""
    return designs[:, :1]


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if a collaborator runs after a required rejection."""
    raise AssertionError("unexpected collaborator work")


def test_top_down_orchestrates_injected_limit_and_exploration_strategies() -> None:
    """Injected strategies keep their limit or exploration mode and the measured responses."""
    candidates = np.array([[-0.75], [-0.5], [0.5], [0.75]])

    def sampler(design_space: Box, number_candidates: int, rng: np.random.Generator) -> FloatArray:
        """Return a copy of the controlled candidate pool."""
        return candidates.copy()

    def optimizer(
        acquisition: Callable[[FloatArray], FloatArray],
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Return the starts unchanged."""
        return starts.copy()

    class RegionalSurrogate(GaussianProcessSurrogate):
        """Use formula-based response regions and increasing controlled uncertainty."""

        def predict(self, designs: FloatArray) -> Prediction:  # type: ignore[override]
            """Predict x**2, so the limit 0.25 lies at |x| = 0.5; deviation rises with |x|."""
            return Prediction(designs**2, 0.2 + np.abs(designs))

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Return the same controlled prediction to acquisition queries."""
            return self.predict(designs)

        def predict_latent_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Return the selected columns of the controlled prediction."""
            return select_prediction(self.predict(designs), measure_index)

        def predict_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Return the selected columns of the overridden prediction."""
            # The overridden predict takes no measure_index, so mean-only region checks need this.
            return select_prediction(self.predict(designs), measure_index)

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
    """Split limits and supplemental exploration request every response region in one round."""
    requests: list[CandidateRequest] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Record the request and return a fixed design for its region."""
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
    assert result.stop_reason == "iterations-completed"


def test_top_down_skips_rounds_without_a_scheduled_request() -> None:
    """Unscheduled rounds make no record and do not take the final checkpoint."""
    designs = iter([0.1, 0.3, 0.6, 0.9])

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next novel design for each exploration request."""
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
    # Rounds 1, 2, 4, 5, and 7 request nothing. Round 6 is the last scheduled round.
    assert [record.iteration for record in result.iterations] == [3, 6]
    assert result.stop_reason == "iterations-completed"
    assert result.completed_rounds == 2
    assert result.evaluated_rows == 5
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == 6


@pytest.mark.parametrize("stop_without_progress", [False, True])
def test_top_down_stops_after_an_empty_requested_round_only_on_request(
    stop_without_progress: bool,
) -> None:
    """Only stop_without_progress=True ends the run at an empty requested round."""
    # Exploration runs in rounds 2, 4, and 6. Round 4 repeats the designs of round 2.
    proposals = {2: [0.1, 0.2], 4: [0.1, 0.2], 6: [0.8, 0.9]}

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next scripted design of the requested round."""
        return CandidateSelection(np.array([[proposals[request.iteration].pop(0)]]))

    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=6,
        individual_limit_cadence=None,
        pure_exploration_cadence=2,
        exploration_strategy=explore,
        stop_without_progress=stop_without_progress,
    )
    if stop_without_progress:
        assert [record.iteration for record in result.iterations] == [2, 4]
        assert result.stop_reason == "no-novel-designs"
        assert result.evaluated_rows == 3
        assert result.completed_rounds == 1
    else:
        assert [record.iteration for record in result.iterations] == [2, 4, 6]
        assert result.stop_reason == "iterations-completed"
        assert result.evaluated_rows == 5
        assert result.completed_rounds == 2
    assert result.iterations[1].selected_designs.shape == (0, 1)
    # The final checkpoint stays at the last model update.
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == (2 if stop_without_progress else 6)
    assert result.effective_options is not None
    route_options = result.effective_options.route_options
    assert route_options is not None
    assert route_options["stop_without_progress"] is stop_without_progress


@pytest.mark.parametrize("stop_without_progress", [False, True])
@pytest.mark.parametrize("retain_trace", [True, False])
def test_top_down_counts_requested_rounds_also_without_a_trace(
    retain_trace: bool,
    stop_without_progress: bool,
) -> None:
    """Every round that calls a strategy counts, with or without a retained trace."""
    # Rounds 2, 4, and 6 call the strategy. Round 4 repeats known designs and updates nothing.
    proposals = {2: [0.1, 0.2], 4: [0.1, 0.2], 6: [0.8, 0.9]}

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next scripted design of the requested round."""
        return CandidateSelection(np.array([[proposals[request.iteration].pop(0)]]))

    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=6,
        individual_limit_cadence=None,
        pure_exploration_cadence=2,
        exploration_strategy=explore,
        stop_without_progress=stop_without_progress,
        retain_trace=retain_trace,
    )
    # A stop after round 4 leaves two requested rounds and one model update.
    assert (result.proposal_rounds, result.completed_rounds) == (
        (2, 1) if stop_without_progress else (3, 2)
    )
    if retain_trace:
        assert result.proposal_rounds == len(result.iterations)
    else:
        assert result.iterations == ()


def test_top_down_trains_on_finite_rows_and_records_a_rejected_design() -> None:
    """A rejected +Inf design stays in the round record and the ledger but not in the fit."""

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
    # The fit drops the rejected design 0.6. The record and the ledger keep it.
    assert_allclose(result.design_samples, [[0.0], [1.0], [0.3]], atol=1e-12)
    assert_allclose(result.measures, [[1.0], [3.0], [1.6]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.0], [1.0], [0.3], [0.6]], atol=1e-12)
    assert (result.evaluated_rows, result.completed_rounds) == (4, 1)


def _inverse_nearest_limit_distance(
    measures: FloatArray, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """Weight each row by 1 / (1 + d), with d the distance to the nearest limit."""
    # A rejected row gives inf - inf, so its weight is not a number (NaN).
    with np.errstate(invalid="ignore"):
        distance = np.minimum(np.abs(measures - lower), np.abs(measures - upper))
    return 1.0 / (1.0 + distance[:, 0])


# The expected weights and predictions at 0, 0.25, 0.5, 0.75, 1 are the G136 reference vector.
@pytest.mark.parametrize(
    ("upper_limit", "rejected_from", "expected"),
    [
        (
            0.5,
            np.inf,
            {
                "initial_weights": [1 / 1.1, 1 / 1.15, 1 / 1.5],
                # The exact weighted line -11/144 + (35/36) x.
                "initial_predictions": [-11 / 144, 24 / 144, 59 / 144, 94 / 144, 129 / 144],
                "final_weights": [1 / 1.1, 1 / 1.15, 1 / 1.5, 1 / 1.1025],
                "final_predictions": [
                    -0.119356024406381,
                    0.1237286811732705,
                    0.366813386752922,
                    0.6098980923325735,
                    0.852982797912225,
                ],
            },
        ),
        (
            None,
            0.9,
            {
                "initial_weights": [1 / 1.1, 1 / 1.15],
                # The exact line through the two retained rows (0, 0) and (0.5, 0.25).
                "initial_predictions": [0.0, 0.125, 0.25, 0.375, 0.5],
                "final_weights": [1 / 1.1, 1 / 1.15, 1 / 1.1025],
                "final_predictions": [
                    -0.0012102689486552989,
                    0.11870110024449873,
                    0.23861246943765274,
                    0.3585238386308068,
                    0.4784352078239608,
                ],
            },
        ),
    ],
    ids=["line-model-two-limits", "line-model-rejected-design"],
)
def test_training_weight_function_weights_the_initial_fit_and_each_update(
    upper_limit: float | None,
    rejected_from: float,
    expected: dict[str, list[float]],
) -> None:
    """The weight rule weights the initial fit and each refit, in fit row order."""

    def measure(designs: FloatArray) -> FloatArray:
        """Return x**2, or +inf for a design at or above rejected_from."""
        return np.where(designs[:, :1] < rejected_from, designs[:, :1] ** 2, np.inf)

    # A line cannot follow x**2, so the weights change the fit. With the limits 0.1 and 0.5,
    # the rows 0, 0.5, 1 have the distances 0.1, 0.15, 0.5. The added row 0.45 has 0.1025.
    # In the rejected case, the NaN weight of the design 1 becomes zero.
    result = train_top_down(
        lambda: PolynomialSurrogate(degree=1),
        measure,
        np.array([[0.0], [0.5], [1.0]]),
        UNIT_BOX,
        lower_limits=0.1,
        upper_limits=upper_limit,
        iterations=1,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.45]])),
        training_weight_function=_inverse_nearest_limit_distance,
    )
    query = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    initial = result.iterations[0].model_before_update
    assert isinstance(initial, PolynomialSurrogate)
    assert isinstance(result.model, PolynomialSurrogate)
    assert initial.sample_weight is not None and result.model.sample_weight is not None
    assert_allclose(initial.sample_weight, expected["initial_weights"], rtol=0, atol=1e-15)
    assert_allclose(
        initial.predict(query).mean[:, 0], expected["initial_predictions"], rtol=1e-12, atol=1e-12
    )
    assert_allclose(result.model.sample_weight, expected["final_weights"], rtol=0, atol=1e-15)
    final = result.model.predict(query).mean[:, 0]
    assert_allclose(final, expected["final_predictions"], rtol=1e-12, atol=1e-12)
    # The weighted line differs from the unweighted line by about 0.011 at x = 0.
    if upper_limit is not None:
        unweighted = PolynomialSurrogate(degree=1).fit(result.design_samples, result.measures)
        assert abs(final[0] - unweighted.predict(query[:1]).mean[0, 0]) > 1e-3


@pytest.mark.parametrize("route", ["factory", "resumed", "mapping"])
def test_training_weight_function_requires_a_weighted_model_before_evaluation(
    route: str,
) -> None:
    """A model whose fit takes no sample_weight fails before any evaluation."""
    calls: list[FloatArray] = []

    def measure(designs: FloatArray) -> FloatArray:
        """Record the designs and return y = x."""
        calls.append(designs)
        return designs[:, :1]

    mapping = RecordingMapping()
    resumed = (
        CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
        if route == "resumed"
        else None
    )
    # The default mapping model is a Gaussian process, which takes no weights.
    with pytest.raises(TypeError, match="sample_weight"):
        if route == "mapping":
            train_top_down_mapping(
                mapping,
                [0.0],
                [1.0],
                upper_limits=0.5,
                iterations=1,
                training_weight_function=_inverse_nearest_limit_distance,
                rng=0,
            )
        else:
            train_top_down(
                GaussianProcessSurrogate if route == "factory" else forbidden,
                measure,
                np.array([[0.0], [0.5], [1.0]]),
                UNIT_BOX,
                upper_limits=0.5,
                iterations=1,
                initial_model=resumed,
                training_weight_function=_inverse_nearest_limit_distance,
            )
    assert calls == []
    assert mapping.calls == []


def test_training_weight_function_rejects_a_wrong_weight_count() -> None:
    """A weight vector without one weight per fit row raises ValueError."""
    # The initial fit has three rows, and the weight function returns two weights.
    with pytest.raises(ValueError, match="one weight per fit row"):
        train_top_down(
            lambda: PolynomialSurrogate(degree=1),
            response,
            np.array([[0.0], [0.5], [1.0]]),
            UNIT_BOX,
            upper_limits=0.5,
            iterations=0,
            training_weight_function=lambda measures, lower, upper: np.ones(2),
        )


def test_top_down_records_skipped_rounds_and_round_stage_times(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The log records the initial fit, a skipped-round warning, and timed round stages."""
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.top_down")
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
    )
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.top_down"]
    # Stage times depend on the machine, so only their number form is checked.
    seconds = r"[0-9.e+-]+"
    expected = [
        (
            logging.INFO,
            rf"Initial model fitted: new evaluations 1; evaluation {seconds} s, "
            rf"fitting {seconds} s",
        ),
        (logging.WARNING, r"No candidate request scheduled\. Skipping iteration 1\."),
        (logging.INFO, r"Starting iteration 2\.\.\."),
        (
            logging.INFO,
            rf"Done with iteration 2: new evaluations 1; proposal {seconds} s, "
            rf"evaluation {seconds} s, fitting {seconds} s",
        ),
        (logging.INFO, r"Completed 1 rounds; iterations-completed"),
    ]
    assert len(records) == len(expected)
    for record, (level, pattern) in zip(records, expected, strict=True):
        assert record.levelno == level
        assert re.fullmatch(pattern, record.getMessage()), record.getMessage()


def test_top_down_rejects_custom_outside_candidates_before_evaluation() -> None:
    """Custom candidates outside the design space fail before the mapping runs."""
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
    """A NaN cadence fails instead of silently disabling candidate requests."""
    with pytest.raises(ValueError, match="cadence"):
        train_top_down(
            LinearSurrogate,
            lambda x: x,
            np.array([[0.0], [1.0]]),
            Box([0], [1]),
            individual_limit_cadence=np.nan,
        )


def test_top_down_can_skip_repeated_evaluations_and_report_them() -> None:
    """With repeat suppression, a known proposal is skipped, counted, and not evaluated."""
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
    """A custom strategy that calls request.model.predict receives the latent uncertainty."""

    class LatentAwareModel(CoordinateSurrogate):
        """Predict y = x with latent deviation 0.1 and response deviation 0.5."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the response deviation 0.5, which includes observation noise."""
            return Prediction(designs[:, :1], np.full_like(designs[:, :1], 0.5), "response")

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Return the latent deviation 0.1, which excludes observation noise."""
            return Prediction(designs[:, :1], np.full_like(designs[:, :1], 0.1), "latent")

    seen: list[tuple[Prediction, FloatArray | None]] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Record the prediction that the strategy sees, then propose x = 0.5."""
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
    # The deviation 0.1 is latent. The response deviation 0.5 would include noise.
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
    """Known pool winners or known refinements cannot hide a lower-ranked novel design."""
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
    """Duplicate pool entries do not take the slot of a second distinct novel design."""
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
    """Selected-output limit acquisition keeps the named latent deviation and its ranking."""

    class DecreasingUncertainty(CoordinateSurrogate):
        """Return the first coordinate as mean and one minus it as latent deviation."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return mean x and latent deviation 1 - x."""
            return Prediction(designs[:, :1], 1.0 - designs[:, :1], "latent")

    strategy = LimitCandidateStrategy(
        number_candidates=2,
        sampler=lambda box, count, rng: np.array([[0.25], [0.75]]),
        acquisition_function=lambda prediction, lower, upper, factor: gaussian_straddle_acquisition(
            prediction, lower, upper, 1.0, uncertainty_kind="latent"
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
    # The deviation 1 - x with factor 1 gives the margins 0.5 at x = 0.25 and 0 at x = 0.75.
    assert_allclose(result.designs, [[0.25]], atol=1e-12)


def test_direct_candidate_strategies_request_latent_gp_acquisition_quantity() -> None:
    """Direct strategies score candidates by latent, not response, Gaussian-process deviation."""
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
        acquisition_function=lambda prediction, lower, upper, factor: gaussian_straddle_acquisition(
            prediction, lower, upper, factor, uncertainty_kind="latent"
        ),
    )
    assert np.all(request.design_space.classify(limit(request).designs)[0])


def test_point_exploration_selects_the_requested_response_region() -> None:
    """Point-model exploration selects 0.1 inside the region [0, 0.4], not 0.9 outside it."""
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
    """Large-pool point exploration selects the design farthest from all observations."""

    class PointSurrogate(CoordinateSurrogate):
        """Predict coordinate means without a standard deviation."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the coordinate means without a standard deviation."""
            return Prediction(super().predict(designs).mean, None)

    # All observations lie at the origin, so a candidate distance is its first coordinate.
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
    """A refined exterior batch cannot cause fallback while a novel regional member exists."""

    class IncreasingUncertainty(CoordinateSurrogate):
        """Give larger coordinates greater uncertainty while keeping mean y = x."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return mean x and deviation x."""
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
    """An initial sampler with too few or too many rows fails before evaluation."""
    with pytest.raises(ValueError, match="sampling"):
        train_top_down_mapping(
            forbidden,
            [0.0],
            [1.0],
            iterations=0,
            number_initial_evaluations=2,
            initial_sampling_function=lambda box, requested, rng: np.zeros((count, 1)),
        )


@pytest.mark.parametrize(
    ("model_type", "error"),
    [
        ("point", ValueError),
        ("pointprediction", ValueError),
        ("point prediction", ValueError),
        (1, TypeError),
    ],
)
def test_top_down_mapping_rejects_model_type_near_misses(
    model_type: str | int,
    error: type[Exception],
) -> None:
    """A near miss of a model type name fails before sampling, as in DesignOptRs."""
    # The name rule folds ASCII case and reads _ as -, but it removes and trims nothing.
    mapping = RecordingMapping()
    with pytest.raises(error, match="model_type"):
        train_top_down_mapping(
            mapping,
            [0.0],
            [1.0],
            upper_limits=0.5,
            model_type=model_type,  # type: ignore[arg-type]
            iterations=1,
            initial_sampling_function=forbidden,
        )
    assert mapping.calls == []


# Each value breaks one rule: a count is not Boolean, is an integer, and is not negative.
@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_top_down_iterations_are_rejected_before_initial_sampling(
    value: bool | float | int,
) -> None:
    """An invalid iteration count fails before sampling or evaluation."""
    with pytest.raises(ValueError, match="iterations"):
        train_top_down_mapping(
            forbidden,
            np.array([0]),
            np.array([1]),
            iterations=value,  # type: ignore[arg-type]
            initial_sampling_function=forbidden,
        )


def test_point_mapping_retains_default_count_and_paired_initial_evidence() -> None:
    """Point workflows keep the default pool count and only the evaluated initial rows."""
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=3,
        iterations=0,
        initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.25], [0.75]]),
    )
    # One design variable gives min(1_000_000, floor(53_687_091 / 11)) = 1_000_000.
    assert result.effective_options.candidate_count == 1_000_000
    assert_allclose(result.initial_designs, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(result.initial_performance, [[0.25], [0.75]], atol=1e-12)


def test_point_mapping_route_option_overrides_the_point_candidate_count() -> None:
    """A route sampler count takes precedence over point_candidate_count."""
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
    mapping: Callable[[FloatArray], tuple[FloatArray, list[float] | None]],
    designs: list[list[float]],
    performance: list[list[float]],
    feasibility_columns: int | None,
) -> None:
    """An empty output group has zero columns, and a vector for one design is one row."""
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
        rng=np.random.default_rng(0),
    )
    assert result.initial_performance is not None
    assert_allclose(result.initial_performance, performance, atol=1e-12)
    if feasibility_columns is not None:
        assert result.initial_physical_feasibility is not None
        assert result.initial_physical_feasibility.shape == (len(designs), feasibility_columns)


def test_top_down_mapping_facade_initializes_forwards_options_and_traces_mapping() -> None:
    """The mapping workflow keeps the selected measures, option precedence, and trace metadata."""
    mapping = RecordingMapping()
    model_options_seen: list[Mapping[str, object]] = []
    sampler_options_seen: list[Mapping[str, object]] = []
    initial_requests: list[tuple[int, int, FloatArray]] = []
    limit_requests: list[tuple[int, object, object]] = []

    def model_factory(**options: int) -> CoordinateSurrogate:
        """Record the constructor options and return a coordinate surrogate."""
        model_options_seen.append(options)
        return CoordinateSurrogate()

    def initial_sampler(
        box: Box, count: int, rng: np.random.Generator, *, marker: int
    ) -> FloatArray:
        """Record the marker, count, and bounds, then return designs at x = 0.4."""
        initial_requests.append((marker, count, box.as_array()))
        return np.full((count, 1), 0.4)

    def limit_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
        common_token: int,
        limit_token: int,
    ) -> FloatArray:
        """Record the limits and option tokens, then propose x = 0.5."""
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
    assert result.iterations[0].response_metadata == {"designs": [[0.5]]}
    assert_allclose(result.iterations[0].performance, [[0.5]], rtol=1e-12, atol=1e-12)


def test_point_prediction_route_with_its_default_model_fits_the_limit_contour() -> None:
    """The default point model fits the limit contour x**2 + y**2 = 0.5."""

    def circle_response(designs: FloatArray) -> FloatArray:
        """Return x**2 + y**2 for each two-dimensional design row."""
        return (designs[:, 0] ** 2 + designs[:, 1] ** 2)[:, None]

    # The default model is a cascade-forward network with 10 hidden units, and the route
    # defaults to 10 initial designs and 30 rounds. The test pins 1000 candidates, the pool
    # of the tolerance calibration, to stay fast. Seeds 0 to 5 keep the contour error below
    # 0.04 at the minimum and locked dependency versions. A smaller network or fewer rounds
    # failed some seeds. The tolerance is 10% of the limit band width.
    result = train_top_down_mapping(
        circle_response,
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        0.0,
        0.5,
        model_type="point-prediction",
        point_candidate_count=1000,
        rng=np.random.default_rng(0),
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    circle = np.sqrt(0.5) * np.column_stack((np.cos(angles), np.sin(angles)))
    assert result.stop_reason == "iterations-completed"
    assert_allclose(result.model.predict(circle).mean, 0.5, atol=0.05)


def test_top_down_mapping_resumes_an_initial_model_without_evaluation() -> None:
    """A fitted initial model skips initial sampling and evaluation."""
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
    """A sampling option cannot silently replace a keyword that the workflow passes."""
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
        )


def test_top_down_mapping_records_an_empty_sampling_round() -> None:
    """A sampler that proposes no designs adds no evaluations or observations."""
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
    )
    assert_allclose(np.concatenate(mapping.calls), [[0.4]], atol=1e-12)
    assert_allclose(empty.design_samples, [[0.4]], atol=1e-12)
    assert_allclose(empty.measures, [[0.4]], atol=1e-12)
    assert empty.iterations[0].selected_designs.shape == (0, 1)


def test_top_down_mapping_deduplicates_all_sampling_batches() -> None:
    """Overlapping regional batches evaluate each distinct design once, aligned with its measure."""
    mapping = RecordingMapping()

    def limit_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
    ) -> FloatArray:
        """Return overlapping limit proposals, with x = 0.75 repeated."""
        if lower_limit is None:
            return np.array([[0.75], [0.5], [0.75]])
        return np.array([[0.25], [0.5]])

    def exploration_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
    ) -> FloatArray:
        """Return overlapping interval or exterior proposals."""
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
    """An unreachable exploration region records its fallback and no acquisition value."""
    # The designs 0.2 and 0.6, grown by 0.1, bound the pool to [0.1, 0.7]. With y = x, no
    # candidate meets y > 1 or y < 0, so both exterior requests fall back. The random
    # sampler ranks by distance, so each acquisition value is NaN.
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
    """A partial-wrapped limit sampler receives the ledger and skips the known design 0.4."""
    mapping = RecordingMapping()
    # For the limits [0, 0.45], 0.4 and 0.6 have relative boundary distances 0.11 and 0.33.
    # Neither meets the cutoff 0.1, so the sampler keeps the nearest one. Only the ledger
    # removes the known design 0.4 first, so the sampler selects 0.6.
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
    )
    assert_allclose(result.iterations[0].selected_designs, [[0.6]], atol=1e-12)
    assert_allclose(np.concatenate(mapping.calls), [[0.4], [0.6]], atol=1e-12)
