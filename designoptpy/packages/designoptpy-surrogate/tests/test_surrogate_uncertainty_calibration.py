# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test classification-error calibration evidence and unavailable error thresholds."""

from __future__ import annotations

import math
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import DeficitConversionPolicy, DeficitScoringPolicy, MappingResult
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    LinearSurrogate,
    Prediction,
    find_uncertainty_score,
    validate_uncertainty_threshold,
)


class CoordinatePrediction:
    """Predict y = x from endpoints on [-1, 1]; the upper limit 0 sets the boundary x = 0."""

    design_samples = np.array([[-1.0], [1.0]])
    measures = np.array([[-1.0], [1.0]])

    def predict(self, designs: np.ndarray) -> Prediction:
        """Return the first coordinate as the only response."""
        return Prediction(designs[:, :1])


def calibration_points(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return evenly spaced designs across the one-dimensional box, endpoints included."""
    del rng
    return np.linspace(box.lower[0], box.upper[0], count)[:, None]


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if physical evaluation runs after a required rejection."""
    raise AssertionError("unexpected physical evaluation")


def test_physical_budget_and_batch_limit_are_independent() -> None:
    """Cheap predictions cover the pool while physical rows respect the budget and batch cap."""
    evaluated: list[np.ndarray] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Record the physical designs and return y = x."""
        evaluated.append(designs.copy())
        return designs[:, :1]

    result = find_uncertainty_score(
        physical_response,
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=17,
        maximum_evaluations=6,
        evaluation_batch_size=4,
        sampling_function=calibration_points,
    )
    assert sum(batch.shape[0] for batch in evaluated) == 6
    assert all(batch.shape[0] <= 4 for batch in evaluated)
    assert result.tested_rows == 6
    assert result.evaluation_budget == 6
    assert np.count_nonzero(np.isfinite(result.predicted_score)) == 17
    assert np.count_nonzero(np.isfinite(result.evaluated_label)) == 6
    assert result.threshold is None
    assert result.status == "NoErrorsObserved"
    assert result.error_count == 0


def test_score_stratified_checks_round_the_evenly_spaced_ranks() -> None:
    """Three checks of six candidates evaluate the sorted ranks 0, 3, and 5."""
    evaluated: list[np.ndarray] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Record the physical designs and return y = x."""
        evaluated.append(designs.copy())
        return designs[:, :1]

    result = find_uncertainty_score(
        physical_response,
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=6,
        maximum_evaluations=3,
        sampling_function=calibration_points,
    )
    # linspace(1, 6, 3) gives 1, 3.5, 6. Rounding half away from zero gives 1, 4, 6, one-based.
    # Truncating the zero-based positions 0, 2.5, 5 would check rank 2 instead of rank 3.
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(result.evaluated_label)), [0, 3, 5])
    np.testing.assert_array_equal(np.vstack(evaluated), result.candidate_designs[[0, 3, 5]])


def test_default_calibration_caps_physical_rows() -> None:
    """Default calibration does not evaluate every row of a large prediction pool."""
    physical_rows: list[int] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Record the physical batch size and return y = x."""
        physical_rows.append(designs.shape[0])
        return designs[:, :1]

    result = find_uncertainty_score(
        physical_response,
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=501,
        sampling_function=calibration_points,
    )
    assert sum(physical_rows) <= 500
    assert all(rows <= 64 for rows in physical_rows)
    assert result.tested_rows < result.candidate_count
    assert result.tested_rows == sum(physical_rows)
    assert np.isnan(result.evaluated_label).any()


def test_error_envelope_is_independent_of_physical_batch_size() -> None:
    """Separated error regions give the envelope 0.75 for any physical batch size."""

    def error_islands(designs: np.ndarray) -> np.ndarray:
        """Return y = x with reversed sign near -0.75 and +0.5."""
        coordinate = designs[:, 0]
        errors = ((coordinate > -0.8) & (coordinate < -0.7)) | (
            (coordinate > 0.4) & (coordinate < 0.6)
        )
        return np.where(errors, -coordinate, coordinate)[:, None]

    # Errors at absolute scores 0.5 and 0.75 lie between correctly classified designs.
    results = [
        find_uncertainty_score(
            error_islands,
            CoordinatePrediction(),
            -np.inf,
            0.0,
            number_candidate_samples=9,
            maximum_evaluations=9,
            evaluation_batch_size=size,
            sampling_function=calibration_points,
        )
        for size in (1, 4)
    ]
    for result in results:
        assert result.status == "ObservedErrors"
        assert result.error_count == 2
        assert result.threshold == pytest.approx(0.75)
        assert_allclose(result.tested_absolute_score_range, [0.0, 1.0], atol=1e-12)
    assert_allclose(results[0].evaluated_score, results[1].evaluated_score, atol=1e-12)


def test_score_search_encloses_unequal_errors_across_separate_batches() -> None:
    """Later physical batches keep the largest normalized error margin."""
    model = LinearSurrogate().fit([[0.0], [1.0]], [-1.0, 1.0])
    result = find_uncertainty_score(
        lambda x: 1.0 - 2.0 * x,
        model,
        -np.inf,
        0.0,
        number_candidate_samples=4,
        evaluation_batch_size=1,
        sampling_function=lambda box, count, rng: np.array([[0.125], [0.375], [0.625], [0.875]]),
        conversion_policy=DeficitConversionPolicy(upper_limit=0.0, normalize_with_measure=True),
    )
    # The training range 2 normalizes the deficits, so the far errors score 0.375.
    assert result.threshold == pytest.approx(0.375)
    assert_allclose(np.abs(result.predicted_score), [0.125, 0.125, 0.375, 0.375], atol=1e-12)
    assert_allclose(result.evaluated_score, -result.predicted_score, atol=1e-12)
    # Four candidates in batches of one give four evaluation records.
    assert len(result.iterations) == 4


def test_score_search_records_checked_multioutput_classifications() -> None:
    """Swapped multi-output predictions keep correct checked labels, deficits, and scores."""

    class SwappedOutputs:
        """Predict (1 - x, x) for physical responses (x, 1 - x) observed on [0, 1]."""

        design_samples = np.array([[0.0], [1.0]])
        measures = np.array([[0.0, 1.0], [1.0, 0.0]])

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return the swapped outputs (1 - x, x) with unit deviation."""
            mean = np.column_stack((1.0 - designs[:, 0], designs[:, 0]))
            return Prediction(mean, np.ones_like(mean))

    def mapping(designs: np.ndarray) -> MappingResult:
        """Return the performance outputs (x, 1 - x) and the feasibility 1 - x."""
        return MappingResult(
            np.column_stack((designs[:, 0], 1.0 - designs[:, 0])), 1.0 - designs[:, :1], {}
        )

    seen_boxes: list[Box] = []

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Record the requested box and return evenly spaced calibration designs."""
        seen_boxes.append(box)
        return calibration_points(box, count, rng)

    # Each output uses [0, 0.6], whose width normalizes the deficits. A positive deficit
    # violates a limit. All five candidates fit the budget, so every one is checked.
    model = SwappedOutputs()
    result = find_uncertainty_score(
        mapping,
        model,
        np.array([0.0, 0.0]),
        np.array([0.6, 0.6]),
        sampling_function=sampler,
        number_candidate_samples=5,
        evaluation_batch_size=3,
    )
    assert result.threshold is None
    assert result.status == "NoErrorsObserved"
    assert seen_boxes
    for box in seen_boxes:
        assert_allclose(box.as_array(), [[0.0], [1.0]], atol=1e-12)
    ordered = np.argsort(result.candidate_designs[:, 0])
    assert_allclose(result.candidate_designs[ordered, 0], [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-12)
    assert_allclose(
        result.predicted_deficit[ordered],
        [
            [2.0 / 3.0, 0.0],
            [0.25, -5.0 / 12.0],
            [-1.0 / 6.0, -1.0 / 6.0],
            [-5.0 / 12.0, 0.25],
            [0.0, 2.0 / 3.0],
        ],
        atol=1e-12,
    )
    assert_allclose(result.evaluated_score, result.predicted_score, atol=1e-12)
    np.testing.assert_array_equal(result.evaluated_label, result.predicted_label)
    assert result.iterations[0].evaluated_score.ndim == 1


@pytest.mark.parametrize("measure_choice", ["performance", "physical-feasibility"])
@pytest.mark.parametrize("lower, upper", [(-np.inf, 0.0), (-2.0, 0.0), (-np.inf, np.inf)])
def test_score_search_retains_infinite_selected_truth_and_metadata(
    measure_choice: str, lower: float, upper: float
) -> None:
    """Infinite selected truth gets correct labels, and the mapping evidence stays."""

    def physical_response(designs: np.ndarray) -> MappingResult:
        """Return signed infinite truth, an unselected two-column group, and metadata."""
        selected = np.where(designs[:, :1] <= 0.0, -np.inf, np.inf)
        other = np.tile([2.0, 3.0], (designs.shape[0], 1))
        metadata = {"evaluated_rows": designs.shape[0]}
        if measure_choice == "performance":
            return MappingResult(selected, other, metadata)
        return MappingResult(other, selected, metadata)

    # Truth is -inf for x <= 0 and +inf otherwise. A finite lower limit rejects -inf,
    # and +inf is rejected even without limits.
    result = find_uncertainty_score(
        physical_response,
        CoordinatePrediction(),
        lower,
        upper,
        measure_choice=measure_choice,
        number_candidate_samples=3,
        maximum_evaluations=3,
        evaluation_batch_size=3,
        sampling_function=calibration_points,
    )
    nonpositive = result.candidate_designs[:, 0] <= 0.0
    if np.isfinite(lower):
        assert not result.evaluated_label.any()
        assert result.error_count == 2
        assert result.threshold == pytest.approx(0.5)
        assert np.isposinf(result.evaluated_score[nonpositive]).all()
    else:
        assert np.array_equal(result.evaluated_label.astype(bool), nonpositive)
        assert_allclose(result.evaluated_score[nonpositive], [-1.0, -1.0], atol=1e-12)
        if np.isfinite(upper):
            assert result.status == "NoErrorsObserved"
            assert result.threshold is None
            assert result.error_count == 0
        else:
            assert result.status == "ObservedErrors"
            assert result.error_count == 1
            assert result.threshold == pytest.approx(1.0)
    assert result.tested_rows == 3
    assert np.isposinf(result.evaluated_score[~nonpositive]).all()
    record = result.iterations[0]
    selected = record.performance if measure_choice == "performance" else record.physical_feasibility
    other = record.physical_feasibility if measure_choice == "performance" else record.performance
    assert selected is not None and selected.shape == (3, 1)
    assert other is not None and other.shape == (3, 2)
    assert np.isinf(selected).all()
    assert record.response_metadata["evaluated_rows"] == record.evaluated_samples.shape[0]


def test_uncertainty_search_checks_box_before_expensive_work() -> None:
    """Sampler rows outside the training box fail before physical evaluation."""
    with pytest.raises(ValueError, match="out-of-bounds"):
        find_uncertainty_score(
            forbidden,
            CoordinatePrediction(),
            -np.inf,
            0.0,
            number_candidate_samples=1,
            sampling_function=lambda box, count, rng: np.array([[3.0]]),
        )


def test_validation_region_replaces_the_training_box() -> None:
    """An explicit validation region replaces the training box; a wrong width fails."""
    # The training designs cover [-1, 1], so [2, 3] is an extrapolation region.
    region = Box([2.0], [3.0])
    result = find_uncertainty_score(
        lambda designs: designs[:, :1],
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=3,
        sampling_function=calibration_points,
        validation_region=region,
    )
    assert_allclose(result.sampling_box.lower, [2.0])
    assert_allclose(result.sampling_box.upper, [3.0])
    assert_allclose(np.sort(result.candidate_designs[:, 0]), [2.0, 2.5, 3.0])
    with pytest.raises(ValueError, match="validation_region"):
        find_uncertainty_score(
            forbidden,
            CoordinatePrediction(),
            -np.inf,
            0.0,
            sampling_function=calibration_points,
            validation_region=Box([2.0, 2.0], [3.0, 3.0]),
        )


def test_uncertainty_search_query_boundary_precedes_expensive_evaluation() -> None:
    """A malformed prediction batch fails before score ranking or evaluation."""

    class MalformedPredictor(CoordinatePrediction):
        """Return one fixed prediction row for any batch."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return a one-row prediction for any batch."""
            return Prediction([[0.25]])

    with pytest.raises(ValueError, match="prediction_batch"):
        find_uncertainty_score(
            forbidden,
            MalformedPredictor(),
            -np.inf,
            0.0,
            number_candidate_samples=2,
            sampling_function=calibration_points,
        )


def _two_error_response(designs: np.ndarray) -> np.ndarray:
    """Return y = x, except y = 3 at the designs 0.25 and 0.75."""
    response = designs[:, :1].copy()
    response[np.isclose(designs[:, 0], 0.25) | np.isclose(designs[:, 0], 0.75)] = 3.0
    return response


@pytest.mark.parametrize(
    ("budget", "checked", "strata", "batches"),
    [
        (
            5,
            [0, 2, 4, 6, 8],
            [[0.5, 0.5625], [0.625, 0.6875], [0.75, 0.8125], [0.875, 0.9375], [1.0, 1.0]],
            [[0, 2], [4, 6], [8]],
        ),
        (
            None,
            list(range(9)),
            [[0.5 + k / 16, 0.5 + k / 16] for k in range(9)],
            [[0, 1], [2, 3], [4, 5], [6, 7], [8]],
        ),
    ],
    ids=["budget-5", "unlimited"],
)
def test_score_search_reports_strata_nearest_error_and_rng_state(
    budget: int | None,
    checked: list[int],
    strata: list[list[float]],
    batches: list[list[int]],
) -> None:
    """The search reports its checked ranks, error band ends, strata, and random state."""
    # The line y = x and the upper limit 2 give a good row the score -(2 - x) / 2. The nine
    # candidates sort to x = 1, 0.875, ..., 0 with absolute scores 0.5, 0.5625, ..., 1. The
    # errors at 0.25 and 0.75 (ranks 6 and 2) give the threshold 0.875 and the nearest 0.625.
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    result = find_uncertainty_score(
        _two_error_response,
        model,
        -np.inf,
        2.0,
        number_candidate_samples=9,
        maximum_evaluations=budget,
        evaluation_batch_size=2,
        sampling_function=calibration_points,
        rng=0,
    )
    assert_allclose(result.candidate_designs[:, 0], np.linspace(1.0, 0.0, 9), atol=1e-12)
    assert_allclose(np.abs(result.predicted_score), 0.5 + np.arange(9) / 16, rtol=1e-12)
    assert result.checked_indices.dtype == np.int64
    assert result.checked_indices.tolist() == checked
    assert result.tested_rows == len(checked)
    assert result.evaluation_budget == budget
    assert result.error_count == 2
    assert result.threshold == pytest.approx(0.875, rel=1e-12)
    assert result.nearest_error_score == pytest.approx(0.625, rel=1e-12)
    assert_allclose(result.score_strata, strata, rtol=1e-12)
    assert [record.checked_indices.tolist() for record in result.iterations] == batches

    # A run with the uniform sampler and the seed 3 repeats its pool from the recorded state.
    default_sampler = find_uncertainty_score(
        lambda designs: designs[:, :1],
        model,
        -np.inf,
        2.0,
        number_candidate_samples=20,
        maximum_evaluations=3,
        rng=3,
    )
    assert default_sampler.initial_rng_state["bit_generator"] == "PCG64"
    bit_generator = np.random.PCG64()
    bit_generator.state = dict(default_sampler.initial_rng_state)
    replay = find_uncertainty_score(
        lambda designs: designs[:, :1],
        model,
        -np.inf,
        2.0,
        number_candidate_samples=20,
        maximum_evaluations=3,
        rng=np.random.Generator(bit_generator),
    )
    np.testing.assert_array_equal(replay.candidate_designs, default_sampler.candidate_designs)


@pytest.mark.parametrize("budget", [True, 0, 2.5, math.inf])
def test_maximum_evaluations_accepts_only_positive_integers_or_none(
    budget: bool | int | float,
) -> None:
    """An invalid budget fails before work, and None checks every candidate."""
    # A Boolean or a float is not a count, and zero checks nothing. No budget is None.
    with pytest.raises(ValueError, match="maximum_evaluations must be a positive integer or None"):
        find_uncertainty_score(
            forbidden,
            CoordinatePrediction(),
            -np.inf,
            0.0,
            number_candidate_samples=7,
            maximum_evaluations=budget,  # type: ignore[arg-type]
            sampling_function=forbidden,
        )
    result = find_uncertainty_score(
        lambda designs: designs[:, :1],
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=7,
        maximum_evaluations=None,
        sampling_function=calibration_points,
    )
    assert result.tested_rows == 7
    assert result.evaluation_budget is None
    assert result.checked_indices.tolist() == list(range(7))


def test_zero_candidate_count_fails_before_sampling() -> None:
    """A zero candidate count fails before sampling, prediction, or evaluation."""
    with pytest.raises(ValueError, match="number_candidate_samples"):
        find_uncertainty_score(
            forbidden,
            CoordinatePrediction(),
            0.0,
            1.0,
            number_candidate_samples=0,
            sampling_function=forbidden,
        )


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_fails_before_prediction(batch_size: int | bool | float) -> None:
    """An invalid physical batch size fails before prediction or storage allocation."""
    with pytest.raises(ValueError, match="evaluation_batch_size"):
        find_uncertainty_score(
            lambda designs: designs[:, :1],
            CoordinatePrediction(),
            -np.inf,
            0.0,
            number_candidate_samples=9,
            evaluation_batch_size=batch_size,  # type: ignore[arg-type]
            sampling_function=calibration_points,
        )


def test_uncertainty_threshold_matches_single_observed_error_score() -> None:
    """One observed error sets the threshold to its absolute predicted score."""
    # The threshold is the largest absolute score of all errors, here the only one.
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.zeros((2, 1), dtype=float))
    result = validate_uncertainty_threshold(
        model,
        np.array([[0.0], [0.5], [1.0]]),
        np.array([[0.0], [1.0], [0.0]]),
        upper_limits=np.array([0.5]),
    )
    assert np.count_nonzero(result.is_misclassified) == 1
    assert result.threshold == pytest.approx(1.0)


@pytest.mark.parametrize("scoring_weight, expected", [(1.0, 0.75), (2.0, 0.5)])
def test_uncertainty_threshold_encloses_every_observed_error(
    scoring_weight: float, expected: float
) -> None:
    """The threshold encloses the largest weighted error margin."""
    # Both labels are wrong: the violation 0.25 at x = 0 and the margin -0.75 at x = 1.
    # The weight w gives the scores 0.25 * w and -0.75 / w: threshold 0.75 (w = 1), 0.5 (w = 2).
    model = LinearSurrogate().fit([[0.0], [1.0]], [0.25, -0.75])
    result = validate_uncertainty_threshold(
        model,
        [[0.0], [1.0]],
        [-1.0, 1.0],
        upper_limits=0.0,
        scoring_policy=DeficitScoringPolicy(deficit_weight=scoring_weight, score_good="worst-case"),
    )
    assert result.threshold == pytest.approx(expected)
    assert np.all(np.abs(result.predicted_score[result.is_misclassified]) <= result.threshold)


def test_observed_normalization_is_frozen_across_predictions_and_evaluations() -> None:
    """One observed range normalizes both predicted and evaluated scores."""
    model = LinearSurrogate().fit([[0.0], [1.0]], [0.25, -0.75])
    result = validate_uncertainty_threshold(
        model,
        [[0.0], [1.0]],
        [-1.0, 1.0],
        conversion_policy=DeficitConversionPolicy(upper_limit=0.0, normalize_with_measure=True),
    )
    # The observed range 2 divides both the predicted and the evaluated measures.
    assert_allclose(result.predicted_score, [0.125, -0.375], atol=1e-12)
    assert_allclose(result.evaluated_score, [-0.5, 0.5], atol=1e-12)
    assert result.threshold == pytest.approx(0.375)


def test_standalone_no_errors_report_observed_coverage() -> None:
    """Without observed errors, the threshold is unavailable and the tested range stays."""
    result = validate_uncertainty_threshold(
        CoordinatePrediction(),
        np.array([[-0.75], [0.5]]),
        np.array([[-0.75], [0.5]]),
        upper_limits=0.0,
    )
    assert result.threshold is None
    assert result.status == "NoErrorsObserved"
    assert result.tested_rows == 2
    assert result.error_count == 0
    assert_allclose(result.tested_absolute_score_range, [0.5, 0.75], atol=1e-12)


@pytest.mark.parametrize(
    ("lower", "upper", "expected_labels"),
    [(-np.inf, 0.0, [True, False]), (-1.0, 0.0, [False, False]), (-np.inf, np.inf, [True, False])],
)
def test_standalone_infinite_truth_preserves_engineering_labels(
    lower: float, upper: float, expected_labels: list[bool]
) -> None:
    """Signed infinite truth keeps its limit-dependent label."""
    # +inf rejects a design even without limits. -inf satisfies an upper-only limit
    # but violates a finite lower limit.
    result = validate_uncertainty_threshold(
        CoordinatePrediction(),
        np.array([[-0.75], [-0.5]]),
        np.array([[-np.inf], [np.inf]]),
        lower_limits=lower,
        upper_limits=upper,
    )
    assert result.evaluated_label.tolist() == expected_labels
    assert result.predicted_label.all()
    assert result.status == "ObservedErrors"
    assert result.error_count == expected_labels.count(False)
    assert np.isneginf(result.evaluated_measures[0, 0])
    assert np.isposinf(result.evaluated_measures[1, 0])
    assert np.isposinf(result.evaluated_score[1])
    assert np.isfinite(result.predicted_measures).all()
    assert result.threshold == pytest.approx(0.5 if np.isfinite(upper) else 1.0)


@pytest.mark.parametrize("api", ["standalone", "search"])
def test_calibration_rejects_nan_truth(api: str) -> None:
    """Not-a-number (NaN) truth fails instead of becoming a label in either API."""
    with pytest.raises(ValueError, match="NaN"):
        if api == "standalone":
            validate_uncertainty_threshold(
                CoordinatePrediction(), np.array([[0.0]]), np.array([[np.nan]]), upper_limits=0.0
            )
        else:
            find_uncertainty_score(
                lambda designs: np.full((designs.shape[0], 1), np.nan),
                CoordinatePrediction(),
                -np.inf,
                0.0,
                number_candidate_samples=3,
                sampling_function=calibration_points,
            )


@pytest.mark.parametrize("api", ["standalone", "search"])
def test_infinite_truth_mode_still_requires_finite_predictions(api: str) -> None:
    """Infinite physical truth does not permit nonfinite prediction means."""

    class InfinitePrediction(CoordinatePrediction):
        """Return an infinite prediction mean with valid retained training."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return +inf for every query row."""
            return Prediction(np.full((designs.shape[0], 1), np.inf))

    with pytest.raises(ValueError, match="finite"):
        if api == "standalone":
            validate_uncertainty_threshold(
                InfinitePrediction(), np.array([[0.0]]), np.array([[-np.inf]]), upper_limits=0.0
            )
        else:
            find_uncertainty_score(
                lambda designs: np.full((designs.shape[0], 1), -np.inf),
                InfinitePrediction(),
                -np.inf,
                0.0,
                number_candidate_samples=3,
                sampling_function=calibration_points,
            )
