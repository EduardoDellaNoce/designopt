# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test classification-error calibration evidence and unavailable error thresholds.

Controlled coordinate predictions define exact classification labels and error margins.
Observe evaluated designs, returned coverage, and score thresholds under independent budgets.

Score stratification samples across ordered predicted-score ranks. It does not assume
classification errors change monotonically with rank. A missing threshold means no error
boundary was observed; it does not establish reliability for unchecked predictions.
"""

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
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            One finite response equal to the first coordinate for each query row.
        """
        return Prediction(designs[:, :1])


def calibration_points(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return equally spaced designs across the supplied one-dimensional box, endpoints included.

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
    np.ndarray
        ``np.linspace(box.lower[0], box.upper[0], count)[:, None]``, using the controlled values
        described above.
    """
    del rng
    return np.linspace(box.lower[0], box.upper[0], count)[:, None]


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


def test_physical_budget_and_batch_limit_are_independent() -> None:
    """Physical observations stay within both caps while prediction covers the candidate pool.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The evaluator records the physical inputs. Cheap predictions do not consume that budget.

    Regression: Prevent cheap candidate predictions from consuming physical budgets or violating
    physical batch caps.
    """
    evaluated: list[np.ndarray] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Return the exact coordinate response and record the physical input designs.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``designs[:, :1]``.
        """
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
    """Six candidates and three checks evaluate the sorted ranks 0, 3, and 5 (zero-based).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The one-based positions ``linspace(1, 6, 3)`` are 1, 3.5, and 6. Rounding half away from zero
    gives the ranks 1, 4, and 6. Zero-based, these are 0, 3, and 5. Truncation of the zero-based
    positions 0, 2.5, and 5 would check rank 2 instead of rank 3.

    Regression: Prevent truncation or ties-to-even rounding from shifting score-stratified
    physical checks.
    """
    evaluated: list[np.ndarray] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Return the exact coordinate response and record the physical input designs.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``designs[:, :1]``.
        """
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
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(result.evaluated_label)), [0, 3, 5])
    np.testing.assert_array_equal(np.vstack(evaluated), result.candidate_designs[[0, 3, 5]])


def test_default_calibration_caps_physical_rows() -> None:
    """The default physical-row cap prevents evaluating a larger cheap candidate pool.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent default calibration from evaluating the entire large prediction pool.
    """
    physical_rows: list[int] = []

    def physical_response(designs: np.ndarray) -> np.ndarray:
        """Report the physical batch size and return the exact coordinate response.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``designs[:, :1]``.
        """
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
    """Separated error regions retain the largest observed margin for small and large batches.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Errors at absolute scores 0.5 and 0.75 are separated by correctly classified designs. Their
    manually known envelope is 0.75 regardless of evaluator batching.

    Regression: Prevent batching or separated error regions from shrinking the observed error
    envelope.
    """

    def error_islands(designs: np.ndarray) -> np.ndarray:
        """Reverse labels only around -0.75 and +0.5, retaining other exact responses.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``np.where(errors, -coordinate, coordinate)[:, None]``, using the controlled values
            described above.
        """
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


def test_score_search_encloses_unequal_errors_across_separate_batches() -> None:
    """Search uses the training reference and the furthest error across batches.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The training range 2 normalizes the deficits, so the far errors score 0.375.

    Regression: Prevent later physical batches from losing the largest normalized error margin.
    """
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
    assert result.threshold == pytest.approx(0.375)
    assert_allclose(np.abs(result.predicted_score), [0.125, 0.125, 0.375, 0.375], atol=1e-12)
    assert_allclose(result.evaluated_score, -result.predicted_score, atol=1e-12)
    # Four candidates in batches of one give four evaluation records.
    assert len(result.iterations) == 4


def test_score_search_records_checked_multioutput_classifications() -> None:
    """Checked classifications agree although the two predicted outputs are swapped.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each output uses the interval [0, 0.6], whose width supplies the normalization divisor. A
    positive deficit means a violated limit; each deficit uses the nearer active limit. At x=0.25,
    the swapped predictions have deficits 0.25 and -5/12. Shared limits and symmetric scoring
    preserve combined labels and scores after the swap. The five-row pool fits the evaluation
    budget, so every candidate is checked. NoErrorsObserved applies to those rows; it does not
    certify the continuous domain.

    Regression: Prevent swapped outputs from corrupting checked labels, normalized deficits, or
    candidate evidence.
    """

    class SwappedOutputs:
        """Predict (1 - x, x) for physical responses (x, 1 - x) observed on [0, 1]."""

        design_samples = np.array([[0.0], [1.0]])
        measures = np.array([[0.0, 1.0], [1.0, 0.0]])

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return the swapped analytic outputs with unit uncertainty.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                The swapped analytic outputs with unit uncertainty.
            """
            mean = np.column_stack((1.0 - designs[:, 0], designs[:, 0]))
            return Prediction(mean, np.ones_like(mean))

    def mapping(designs: np.ndarray) -> MappingResult:
        """Return the two physical performance outputs and one feasibility output.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            The two physical performance outputs and one feasibility output.
        """
        return MappingResult(
            np.column_stack((designs[:, 0], 1.0 - designs[:, 0])), 1.0 - designs[:, :1], {}
        )

    seen_boxes: list[Box] = []

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Record the requested box and return equally spaced one-dimensional calibration designs.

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
        np.ndarray
            ``calibration_points(box, count, rng)``.
        """
        seen_boxes.append(box)
        return calibration_points(box, count, rng)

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
    with pytest.raises(ValueError, match="number_candidate_samples"):
        find_uncertainty_score(mapping, model, 0.0, 1.0, number_candidate_samples=0)


@pytest.mark.parametrize("measure_choice", ["solution", "physical-feasibility"])
@pytest.mark.parametrize("lower, upper", [(-np.inf, 0.0), (-2.0, 0.0), (-np.inf, np.inf)])
def test_score_search_retains_infinite_selected_truth_and_metadata(
    measure_choice: str, lower: float, upper: float
) -> None:
    """Calibration labels selected infinite truth and retains mapping measures and evidence.

    Parameters
    ----------
    measure_choice : str
        Case value: ``'solution'``, ``'physical-feasibility'``.
    lower : float
        Case value: ``-np.inf``, ``-2.0``.
    upper : float
        Case value: ``0.0``, ``np.inf``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Truth is negative infinity for nonpositive designs and positive infinity otherwise. A finite
    lower limit rejects negative infinity. Disabled limits still reject positive infinity. The
    unselected two-column measures does not determine these labels.

    Regression: Prevent selected infinite truth from losing engineering labels or unselected
    mapping evidence.
    """

    def physical_response(designs: np.ndarray) -> MappingResult:
        """Return selected signed truth, an unselected two-column group, and batch evidence.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Selected signed truth, an unselected two-column group, and batch evidence.
        """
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
    assert record.response_metadata["evaluated_rows"] == record.evaluated_samples.shape[0]


def test_uncertainty_search_checks_box_before_expensive_work() -> None:
    """Sampler rows outside the training box are rejected before physical evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent out-of-box sampler output from reaching expensive calibration evaluation.
    """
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
    """An explicit region beyond the training box is sampled; a wrong width fails first.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The training designs cover [-1, 1]. The region [2, 3] lies outside them, as an extrapolation
    check needs.

    Regression: Prevent explicit extrapolation regions from being replaced by training bounds.
    """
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
    """A malformed prediction batch fails before score ranking or evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed prediction rows from reaching expensive calibration evaluation.
    """

    class MalformedPredictor(CoordinatePrediction):
        """Return one fixed scalar prediction to test calibration batch-row validation."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return a deliberately undersized finite prediction matrix.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                A deliberately undersized finite prediction matrix.
            """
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
    """Return ``y = x`` except ``y = 3`` at the designs 0.25 and 0.75.

    Parameters
    ----------
    designs : np.ndarray
        One-column design coordinates, one row per sample.

    Returns
    -------
    np.ndarray
        One response column. With the upper limit 2, the designs 0.25 and 0.75 violate it,
        and every other design in ``[0, 1]`` satisfies it.
    """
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
    """The search reports its checked ranks, error band ends, strata, and random state.

    Parameters
    ----------
    budget : int or None
        ``maximum_evaluations`` of the run. None checks every candidate.
    checked : list of int
        Expected zero-based checked ranks.
    strata : list of list of float
        Expected ``score_strata`` rows.
    batches : list of list of int
        Expected checked ranks of each evaluation batch of at most 2 rows.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A line through ``(0, 0)`` and ``(1, 1)`` predicts ``y = x``. The upper limit 2 is the
    normalization factor, so a good row scores ``-(2 - x) / 2``. The nine candidates
    ``0, 0.125, ..., 1`` sort to ``x = 1, 0.875, ..., 0`` with absolute scores
    ``0.5, 0.5625, ..., 1``. The response violates the limit at 0.25 and 0.75 (sorted ranks 6
    and 2), so both are errors when checked: ``threshold`` is 0.875 and
    ``nearest_error_score`` is 0.625. With checks at ranks ``0, 2, 4, 6, 8``, the stratum
    boundaries are ``0, 2, 4, 6, 8, 9``. Without a budget, each stratum is one rank. A run
    with the uniform sampler and the seed 3 then repeats its pool from the recorded state.

    Regression: the search must report the error band ends, the coverage strata, and the
    random state needed for replay.
    """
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
    """The physical-row budget is a positive integer, or None for no budget.

    Parameters
    ----------
    budget : bool | int | float
        Invalid budget: ``True``, ``0``, ``2.5``, or ``math.inf``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A Boolean and a float are not counts, and zero checks nothing, so each raises before the
    sampler or the model runs. The unlimited budget is None, not infinity, so one spelling
    exists. With None, every one of the 7 candidates is checked.

    Regression: an invalid budget must fail before work, and None must check every candidate.
    """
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


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_fails_before_prediction(batch_size: int | bool | float) -> None:
    """Only a positive integer can define physical batch storage.

    Parameters
    ----------
    batch_size : int | bool | float
        Case value: ``0``, ``-1``, ``True``, ``1.5``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid physical batch sizes from reaching prediction or storage allocation.
    """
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
    """One observed classification error sets the threshold to its absolute predicted score.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Calibration uses the maximum absolute predicted score among all observed errors. This fixture
    has one error, so its score defines the complete observed error envelope.

    Regression: Prevent a single observed classification error from losing its score threshold.
    """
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
    """Unequal error margins use the conservative maximum on one shared score scale.

    Parameters
    ----------
    scoring_weight : float
        Case value: ``1.0``, ``2.0``.
    expected : float
        Case value: ``0.75``, ``0.5``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The model predicts the violation 0.25 at x = 0 and the margin -0.75 at x = 1, and both labels
    are wrong. The weight w multiplies a violation and divides a satisfying margin, the sign rule of
    ``measure_to_deficit``, so the scores are 0.25 * w and -0.75 / w. The threshold is the larger
    absolute score: 0.75 for w = 1 and 0.5 for w = 2.

    Regression: Prevent the uncertainty threshold from excluding a larger observed weighted error
    margin.
    """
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
    """The observed range of two provides one common divisor for both sources.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent separate normalization scales from making predicted and observed scores
    incomparable.
    """
    model = LinearSurrogate().fit([[0.0], [1.0]], [0.25, -0.75])
    result = validate_uncertainty_threshold(
        model,
        [[0.0], [1.0]],
        [-1.0, 1.0],
        conversion_policy=DeficitConversionPolicy(upper_limit=0.0, normalize_with_measure=True),
    )
    assert_allclose(result.predicted_score, [0.125, -0.375], atol=1e-12)
    assert_allclose(result.evaluated_score, [-0.5, 0.5], atol=1e-12)
    assert result.threshold == pytest.approx(0.375)


def test_standalone_no_errors_report_observed_coverage() -> None:
    """Correct checked labels leave the threshold unavailable and retain their observed range.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent absent observed errors from becoming an invented trust threshold or losing
    coverage evidence.
    """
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
    """Infinite truth retains neutral and rejected-design meanings under the active limits.

    Parameters
    ----------
    lower : float
        Case value: ``-np.inf``, ``-1.0``.
    upper : float
        Case value: ``0.0``, ``np.inf``.
    expected_labels : list[bool]
        Case value: ``[True, False]``, ``[False, False]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Positive infinity rejects a design even without limits. Negative infinity satisfies an
    upper-only limit, but violates a finite lower limit. Predictions remain finite.

    Regression: Prevent signed infinite physical truth from losing its limit-dependent
    engineering meaning.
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


@pytest.mark.parametrize("api", ["standalone", "search"])
def test_calibration_rejects_nan_truth(api: str) -> None:
    """not a number (NaN) truth cannot produce a reliable classification label in either calibration
    API.

    Parameters
    ----------
    api : str
        Case value: ``'standalone'``, ``'search'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent missing physical truth from being converted to a classification label.
    """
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
    """Physical truth signals do not permit nonfinite model prediction means.

    Parameters
    ----------
    api : str
        Case value: ``'standalone'``, ``'search'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent physical-infinity support from accepting nonfinite model predictions.
    """

    class InfinitePrediction(CoordinatePrediction):
        """Return an invalid infinite prediction mean with otherwise valid retained training."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return positive infinity for every query row.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Positive infinity for every query row.
            """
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
