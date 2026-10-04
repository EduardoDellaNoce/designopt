"""Test bounded calibration evidence and unavailable error thresholds.

Controlled coordinate predictions define exact classification labels and error margins.
Observe evaluated designs, returned coverage, and score thresholds under independent budgets.

Score stratification samples across ordered predicted-score ranks. It does not assume
classification errors change monotonically with rank. A missing threshold means no error
boundary was observed; it does not establish reliability for unchecked predictions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import MappingResult
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate import LearningWorkPolicy, Prediction
from designopt.surrogate.learning_boundaries import _evaluate_bottom_up
from designopt.surrogate.validation import (
    find_uncertainty_score,
    validate_uncertainty_threshold,
)


class CoordinatePrediction:
    """Predict the first coordinate with retained observations on [-1, 1].

    The formula provides an analytic zero classification boundary for an upper limit of zero.
    Retained endpoints establish the sampling box without any statistical fitting.
    """

    design_samples = np.array([[-1.0], [1.0]])
    measures = np.array([[-1.0], [1.0]])

    def predict(self, designs: np.ndarray) -> Prediction:
        """Return one finite response equal to the first coordinate for each query row.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Coordinates of the controlled query designs.

        Returns
        -------
        Prediction
            Sample-aligned first-coordinate means, without uncertainty estimates.
        """
        return Prediction(designs[:, :1])


def calibration_points(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return equally spaced designs across the supplied one-dimensional box.

    Parameters
    ----------
    box : Box
        Finite interval containing the retained training designs.
    count : int
        Number of candidate designs requested by calibration.
    rng : numpy.random.Generator
        Unused random source. Fixed coordinates isolate the calibration behavior.

    Returns
    -------
    ndarray of shape (count, 1)
        Equally spaced coordinates, including both interval endpoints.
    """
    del rng
    return np.linspace(box.lower[0], box.upper[0], count)[:, None]


def test_physical_budget_and_batch_limit_are_independent() -> None:
    """Physical observations stay within both caps while prediction covers the candidate pool.

    The evaluator records the physical inputs. Cheap predictions do not consume that budget.
    """
    evaluated: list[np.ndarray] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Return the exact coordinate response and record the physical input designs."""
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
    assert result.work.completed_predictor_rows == 17
    assert np.count_nonzero(np.isfinite(result.evaluated_label)) == 6
    assert result.threshold is None
    assert result.status == "NoErrorsObserved"
    assert result.error_count == 0


def test_default_calibration_caps_physical_rows() -> None:
    """The default physical-row cap prevents evaluating a larger cheap candidate pool."""
    physical_rows: list[int] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Report the physical batch size and return the exact coordinate response."""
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


def test_resource_budget_limits_physical_observations() -> None:
    """A smaller supplied resource cap reduces physical work and remains visible in diagnostics."""
    result = find_uncertainty_score(
        lambda designs: designs[:, :1],
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=9,
        maximum_evaluations=6,
        resource_policy=ResourceBudgetPolicy(maximum_evaluations=3),
        sampling_function=calibration_points,
    )

    assert result.tested_rows == 3
    assert result.requested_evaluation_budget == 6
    assert result.evaluation_budget == 3
    assert np.count_nonzero(np.isfinite(result.evaluated_label)) == 3


def test_error_envelope_is_independent_of_physical_batch_size() -> None:
    """Separated error regions retain the largest observed margin for small and large batches.

    Errors at absolute scores 0.5 and 0.75 are separated by correctly classified designs.
    Their manually known envelope is 0.75 regardless of evaluator batching.
    """

    def error_islands(designs: np.ndarray) -> np.ndarray:
        """Reverse labels only around -0.75 and +0.5, retaining other exact responses."""
        coordinate = designs[:, 0]
        errors = ((coordinate > -0.8) & (coordinate < -0.7)) | (
            (coordinate > 0.4) & (coordinate < 0.6)
        )
        return np.where(errors, -coordinate, coordinate)[:, None]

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


def test_zero_physical_coverage_reports_insufficient_evidence() -> None:
    """A zero-round policy leaves threshold and score range unavailable without physical calls."""

    def forbidden(designs: np.ndarray) -> np.ndarray:
        """Fail clearly if a physical evaluation bypasses the proposal-round budget."""
        pytest.fail("physical evaluation exceeded the zero-round budget")

    result = find_uncertainty_score(
        forbidden,
        CoordinatePrediction(),
        -np.inf,
        0.0,
        number_candidate_samples=9,
        sampling_function=calibration_points,
        work_policy=LearningWorkPolicy(maximum_proposal_rounds=0),
    )

    assert result.status == "InsufficientEvidence"
    assert result.threshold is None
    assert result.tested_absolute_score_range is None
    assert result.tested_rows == 0
    assert result.error_count == 0
    assert np.isnan(result.evaluated_label).all()


def test_standalone_no_errors_report_observed_coverage() -> None:
    """Correct checked labels leave the threshold unavailable and retain their observed range."""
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


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_fails_before_prediction(batch_size: object) -> None:
    """Only a positive integer can define physical batch storage."""
    with pytest.raises(ValueError, match="evaluation_batch_size"):
        find_uncertainty_score(
            lambda designs: designs[:, :1],
            CoordinatePrediction(),
            -np.inf,
            0.0,
            number_candidate_samples=9,
            evaluation_batch_size=batch_size,
            sampling_function=calibration_points,
        )


@pytest.mark.parametrize(
    ("lower", "upper", "expected_labels"),
    [(-np.inf, 0.0, [True, False]), (-1.0, 0.0, [False, False]), (-np.inf, np.inf, [True, False])],
)
def test_standalone_infinite_truth_preserves_engineering_labels(
    lower: float, upper: float, expected_labels: list[bool]
) -> None:
    """Infinite truth retains neutral and rejected-design meanings under the active limits.

    Positive infinity rejects a design even without limits. Negative infinity satisfies
    an upper-only limit, but violates a finite lower limit. Predictions remain finite.
    """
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


@pytest.mark.parametrize("measure_choice", ["solution", "physical-feasibility"])
@pytest.mark.parametrize("lower, upper", [(-np.inf, 0.0), (-2.0, 0.0), (-np.inf, np.inf)])
def test_score_search_retains_infinite_selected_truth_and_metadata(
    measure_choice: str, lower: float, upper: float
) -> None:
    """Calibration labels selected infinite truth and retains mapping channels and evidence.

    Truth is negative infinity for nonpositive designs and positive infinity otherwise.
    A finite lower limit rejects negative infinity. Disabled limits still reject
    positive infinity. The unselected two-column channel does not determine these labels.
    """

    def physical_response(designs: np.ndarray) -> MappingResult:
        """Return selected signed truth, an unselected two-column group, and batch evidence."""
        selected = np.where(designs[:, :1] <= 0.0, -np.inf, np.inf)
        other = np.tile([2.0, 3.0], (designs.shape[0], 1))
        metadata = {"evaluated_rows": designs.shape[0]}
        if measure_choice == "solution":
            return MappingResult(selected, other, metadata)
        return MappingResult(other, selected, metadata)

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
    selected = record.performance if measure_choice == "solution" else record.physical_feasibility
    other = record.physical_feasibility if measure_choice == "solution" else record.performance
    assert selected is not None and selected.shape == (3, 1)
    assert other is not None and other.shape == (3, 2)
    assert np.isinf(selected).all()
    assert record.mapping_metadata["evaluated_rows"] == record.evaluated_samples.shape[0]


@pytest.mark.parametrize("api", ["standalone", "search"])
def test_calibration_rejects_nan_truth(api: str) -> None:
    """NaN truth cannot produce a reliable classification label in either calibration API."""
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


def test_infinite_truth_coercion_does_not_loosen_regression_boundary() -> None:
    """The scoped truth mode retains signals while the regression boundary rejects them."""
    designs = np.array([[0.0], [1.0]])

    def physical_response(designs: np.ndarray) -> tuple[np.ndarray, None, dict[str, int]]:
        """Return a response vector with signed signals and the physical row count."""
        return np.array([-np.inf, np.inf]), None, {"rows": designs.shape[0]}

    truth = _evaluate_bottom_up(physical_response, designs, allow_infinite=True)
    assert truth.performance is not None and truth.performance.shape == (2, 1)
    assert np.isneginf(truth.performance[0, 0])
    assert np.isposinf(truth.performance[1, 0])
    assert truth.physical_feasibility is None
    assert truth.metadata["rows"] == designs.shape[0]
    with pytest.raises(ValueError, match="performance"):
        _evaluate_bottom_up(physical_response, designs)


@pytest.mark.parametrize("api", ["standalone", "search"])
def test_infinite_truth_mode_still_requires_finite_predictions(api: str) -> None:
    """Physical truth signals do not permit nonfinite model prediction means."""

    class InfinitePrediction(CoordinatePrediction):
        """Return an invalid infinite prediction mean with otherwise valid retained training."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return positive infinity for every query row to exercise prediction validation."""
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
