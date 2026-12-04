# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Bayesian uncertainty learning and basic acquisition-ranked active learning."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import MappingResult
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    BayesianUncertaintyOptions,
    GaussianProcessSurrogate,
    LinearSurrogate,
    Prediction,
    SnapshotMode,
    scipy_uncertainty_optimizer,
    train_active,
    train_bayesian_uncertainty,
)

UNIT_BOX = Box(np.array([0.0]), np.array([1.0]))


class CoordinateSurrogate:
    """Retain observations and predict y = x in every output."""

    def __init__(
        self, deviation_function: Callable[[FloatArray, int], FloatArray] | None = None
    ) -> None:
        """Store the deviation callback without fitting.

        Parameters
        ----------
        deviation_function : Callable[[FloatArray, int], FloatArray] | None
            Maps designs and the output count to deviations. None gives unit deviations.
        """
        self.deviation_function = deviation_function
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> CoordinateSurrogate:
        """Retain copies of the observations without numerical fitting."""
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
        """Return the first coordinate in each output and the controlled deviation."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        if self.deviation_function is None:
            return Prediction(mean, np.ones_like(mean))
        return Prediction(mean, self.deviation_function(designs, columns))


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the analytic response y = x."""
    return designs[:, :1]


def endpoint_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return equally spaced designs that include both box endpoints."""
    return np.linspace(box.lower[0], box.upper[0], count)[:, None]


def keep_starts(
    acquisition: Callable[[FloatArray], FloatArray],
    box: Box,
    starts: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the sampled starts so that ranking alone selects the designs."""
    return starts.copy()


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if physical evaluation runs after a required boundary rejection."""
    raise AssertionError("unexpected physical evaluation")


def test_bayesian_uncertainty_selects_one_optimized_design_per_output() -> None:
    """Each output gets its own uncertainty maximum: x = 1 for output one, x = 0 for two."""
    calls: list[FloatArray] = []

    def mapping(designs: FloatArray) -> MappingResult:
        """Record physical inputs and return outputs x and 1 - x plus feasibility 1 - x."""
        calls.append(designs.copy())
        performance = np.column_stack((designs[:, 0], 1.0 - designs[:, 0]))
        return MappingResult(performance, 1.0 - designs[:, :1], {})

    def deviation(samples: FloatArray, columns: int) -> FloatArray:
        """Return deviations x + 1 and 2 - x for the two outputs."""
        return np.column_stack((samples[:, 0] + 1.0, 2.0 - samples[:, 0]))

    result = train_bayesian_uncertainty(
        mapping,
        UNIT_BOX,
        iterations=1,
        number_initial_evaluations=2,
        model_factory=lambda: CoordinateSurrogate(deviation),
        allow_repeated_evaluations=True,
        batch_size=3,
        initial_sampling_function=endpoint_sampler,
        sampling_function=endpoint_sampler,
        optimizer=keep_starts,
        rng=np.random.default_rng(2),
    )
    assert len(result.iterations) == 1
    assert len(result.iterations[0].selections) == 2
    # The default policy (cadence 1) keeps the pre-update model of every round.
    assert result.iterations[0].model_before_update is not None
    assert result.iterations[0].model_parameters_before_update is None
    assert result.options.snapshot_policy.mode is SnapshotMode.FULL_MODELS
    assert_allclose(result.iterations[0].evaluated_designs, [[1.0], [0.0]], rtol=1e-12, atol=1e-12)
    assert result.design_samples.shape == (4, 1)
    assert_allclose(
        np.sort(np.concatenate(calls)[:, 0]), [0.0, 0.0, 1.0, 1.0], rtol=1e-12, atol=1e-12
    )
    assert_allclose(result.measures, [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], atol=1e-12)


def test_bayesian_options_reject_a_zero_batch_size() -> None:
    """A zero Bayesian batch size raises before candidate selection."""
    with pytest.raises(ValueError, match="batch_size"):
        BayesianUncertaintyOptions(batch_size=0)


@pytest.mark.parametrize("allow_repeats, expected", [(False, 0.75), (True, 0.25)])
def test_bayesian_ranks_eligible_candidates_before_selecting(
    allow_repeats: bool, expected: float
) -> None:
    """A known best candidate does not hide the next eligible novel design."""
    # The deviation 1 - x ranks 0.25 above 0.75, and 0.25 is already observed.
    model = CoordinateSurrogate(lambda designs, columns: 1.0 - designs[:, :1]).fit(
        np.array([[0.25]]), np.array([[0.25]])
    )
    result = train_bayesian_uncertainty(
        lambda x: x,
        UNIT_BOX,
        initial_model=model,
        iterations=1,
        batch_size=2,
        sampling_function=lambda box, count, rng: np.resize(np.array([[0.25], [0.75]]), (count, 1)),
        optimizer=keep_starts,
        allow_repeated_evaluations=allow_repeats,
    )
    assert_allclose(result.iterations[0].evaluated_designs, [[expected]], atol=1e-12)


def test_bayesian_uncertainty_resumes_initial_model_without_mapping_initialization() -> None:
    """Resuming a fitted model skips initial sampling and evaluation."""
    result = train_bayesian_uncertainty(
        forbidden,
        UNIT_BOX,
        iterations=0,
        initial_model=CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
    )
    assert_allclose(result.model.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.model.measures, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.model.predict([[0.25], [0.75]]).mean, [[0.25], [0.75]], atol=1e-12)
    assert result.initial_designs.shape == (0, 1)


def test_bayesian_uncertainty_writes_progress_to_its_module_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A resumed run without rounds logs only its INFO completion record to the module logger."""
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.active_learning")
    train_bayesian_uncertainty(
        forbidden,
        UNIT_BOX,
        iterations=0,
        initial_model=CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
    )
    # The resumed run fits nothing at the start and has no round, so only completion logs.
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.active_learning"]
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "Completed 0 rounds; iterations-completed")
    ]


def test_bayesian_rejects_complex_sampler_output_before_evaluation() -> None:
    """Complex sampler coordinates raise instead of losing their imaginary part."""
    with pytest.raises(ValueError, match="real numeric"):
        train_bayesian_uncertainty(
            forbidden,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5 + 0.1j),
            iterations=0,
        )


def test_basic_active_learning_is_seeded_and_adds_bounded_samples() -> None:
    """Seeded basic learning repeats its bounded designs and keeps their measured values."""

    def measure(x: np.ndarray) -> np.ndarray:
        """Return the squared first coordinate as one response per design row."""
        return (x[:, 0] ** 2)[:, None]

    first, second = (
        train_active(
            lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            measure,
            np.array([[-1.0], [0.0], [1.0]]),
            lower_bounds=np.array([-1.0]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.25]),
            iterations=2,
            candidate_count=40,
            rng=np.random.default_rng(3),
        )
        for _ in range(2)
    )
    # Two iterations add one design each to the three initial designs.
    assert first.design_samples.shape == (5, 1)
    assert_allclose(first.design_samples, second.design_samples, rtol=0.0, atol=1e-12)
    assert np.all(first.design_samples >= -1.0)
    assert np.all(first.design_samples <= 1.0)
    assert_allclose(first.measures, first.design_samples**2, atol=1e-12)


@pytest.mark.parametrize("form", ["writable", "read_only", "prediction_view"])
def test_basic_learning_accepts_acquisition_buffers_without_mutation(form: str) -> None:
    """Writable, read-only, and prediction-view scores rank the novel design and stay unchanged."""
    # The known design 0.0 has the higher score in the writable and read-only forms.
    scores = np.array([10.0, 1.0])
    scores.flags.writeable = form == "writable"
    acquisition = (
        (lambda prediction, *_: prediction.mean[:, 0])
        if form == "prediction_view"
        else (lambda *_: scores)
    )
    result = train_active(
        CoordinateSurrogate,
        response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=1,
        candidate_count=2,
        sampling_function=lambda *_: np.array([[0.0], [0.25]]),
        acquisition_function=acquisition,
    )
    assert_allclose(result.design_samples, [[0.0], [0.25]], atol=1e-12)
    assert_allclose(scores, [10.0, 1.0], atol=1e-12)


def test_basic_active_learning_rejects_invalid_bounds_before_evaluation() -> None:
    """Malformed sampling bounds raise before the expensive evaluator is called."""
    with pytest.raises(ValueError, match="bounds"):
        train_active(
            LinearSurrogate,
            forbidden,
            np.array([[0.5]]),
            lower_bounds=np.array([np.nan]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.0]),
            iterations=0,
        )


@pytest.mark.parametrize(
    ("control", "value"),
    [("iterations", True), ("candidate_count", 1.5), ("iterations", -1), ("candidate_count", 0)],
)
def test_basic_integer_controls_are_rejected_before_evaluation(
    control: str, value: bool | float | int
) -> None:
    """Invalid integer controls raise before the expensive evaluator is called."""
    # A Boolean is not a count, and a count must be an integer.
    # The iteration count may be zero but not negative; the candidate count must be positive.
    options: dict[str, object] = {"iterations": 1, "candidate_count": 2, control: value}
    with pytest.raises(ValueError, match=control):
        train_active(
            CoordinateSurrogate,
            forbidden,
            np.array([[0.0]]),
            lower_bounds=np.array([0]),
            upper_bounds=np.array([1]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([1]),
            **options,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("retain_trace", [True, False])
def test_bayesian_trainer_counts_requested_rounds_also_without_a_trace(
    retain_trace: bool,
) -> None:
    """``proposal_rounds`` counts every round that requested proposals, also without a trace."""
    settings: dict[str, object] = {
        "number_initial_evaluations": 2,
        "model_factory": CoordinateSurrogate,
        "batch_size": 2,
        "initial_sampling_function": endpoint_sampler,
        "sampling_function": endpoint_sampler,
        "optimizer": keep_starts,
        "retain_trace": retain_trace,
        "rng": 5,
    }
    # The initial designs are the endpoints 0 and 1; with repeats, both rounds propose.
    two_rounds = train_bayesian_uncertainty(
        response, UNIT_BOX, iterations=2, allow_repeated_evaluations=True, **settings
    )
    # Without repeats, round 1 finds no novel design: it counts but completes nothing.
    empty_round = train_bayesian_uncertainty(response, UNIT_BOX, iterations=2, **settings)
    # The two initial evaluations use the whole budget, so no round starts.
    no_round = train_bayesian_uncertainty(
        response, UNIT_BOX, iterations=2, max_evaluations=2, **settings
    )
    assert (two_rounds.proposal_rounds, two_rounds.completed_rounds) == (2, 2)
    assert (empty_round.proposal_rounds, empty_round.completed_rounds) == (1, 0)
    assert empty_round.stop_reason == "no-novel-designs"
    assert (no_round.proposal_rounds, no_round.completed_rounds) == (0, 0)
    for result in (two_rounds, empty_round, no_round):
        expected_records = result.proposal_rounds if retain_trace else 0
        assert len(result.iterations) == expected_records


def test_uncertainty_optimizer_reports_each_start() -> None:
    """The SciPy uncertainty optimizer keeps aligned per-start evidence that sums to the total."""
    # Two starts run two independent bounded solves toward the maximum at 0.7.
    result = scipy_uncertainty_optimizer(
        lambda x: 1.0 - (x[:, 0] - 0.7) ** 2,
        UNIT_BOX,
        np.array([[0.1], [0.9]]),
        np.random.default_rng(0),
    )
    assert result.trials is not None
    assert len(result.trials) == 2
    assert result.objective is not None
    for row, trial in enumerate(result.trials):
        np.testing.assert_array_equal(trial.designs, result.designs[row : row + 1])
        assert trial.objective is not None
        assert trial.objective[0] == result.objective[row]
        assert trial.trials is None
    # Combined counts are sums over the starts, and the combined flag is their conjunction.
    assert sum(trial.predictor_rows or 0 for trial in result.trials) == result.predictor_rows
    assert (
        sum(trial.optimizer_iterations or 0 for trial in result.trials)
        == result.optimizer_iterations
    )
    assert tuple(code for trial in result.trials for code in trial.status_codes) == (
        result.status_codes
    )
    assert result.converged is all(trial.converged for trial in result.trials)


def test_bayesian_trainer_keeps_per_start_evidence_of_every_measure_and_round() -> None:
    """Round records keep per-start optimizer evidence, and None for a coordinate-only optimizer."""

    def mapping(designs: FloatArray) -> MappingResult:
        """Return the outputs ``x`` and ``1 - x``."""
        return MappingResult(np.column_stack((designs[:, 0], 1.0 - designs[:, 0])), None, {})

    def deviation(samples: FloatArray, columns: int) -> FloatArray:
        """Return the deviation ``1 + x (1 - x)`` for every requested output."""
        values = 1.0 + samples[:, 0] * (1.0 - samples[:, 0])
        return np.repeat(values[:, None], columns, axis=1)

    settings: dict[str, object] = {
        "iterations": 2,
        "number_initial_evaluations": 2,
        "model_factory": lambda: CoordinateSurrogate(deviation),
        "allow_repeated_evaluations": True,
        "batch_size": 3,
        "initial_sampling_function": endpoint_sampler,
        "sampling_function": endpoint_sampler,
        "rng": 7,
    }
    # Two outputs with batch_size=3 run three starts per measure and round.
    result = train_bayesian_uncertainty(mapping, UNIT_BOX, **settings)
    assert len(result.iterations) == 2
    for record in result.iterations:
        assert len(record.selections) == 2
        for selection in record.selections:
            assert selection.optimizer_result is not None
            assert selection.optimizer_result.trials is not None
            assert len(selection.optimizer_result.trials) == 3
    # A coordinate-only optimizer returns a plain matrix, so it reports no evidence.
    plain = train_bayesian_uncertainty(mapping, UNIT_BOX, optimizer=keep_starts, **settings)
    assert all(
        selection.optimizer_result is None
        for record in plain.iterations
        for selection in record.selections
    )
